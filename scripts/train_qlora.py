import argparse
import inspect
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default="",
                        help="Path to existing LoRA adapter to continue training from (for curriculum)")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--dev_file", type=str, default="")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--report_file", type=str, default="")
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_eval_samples", type=int, default=0)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--no_4bit", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine",
                        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"])
    parser.add_argument("--optim", type=str, default="adamw_torch_fused")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--load_best_model_at_end", action="store_true")
    parser.add_argument("--metric_for_best_model", type=str, default="eval_loss")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--run_smoke_generate", action="store_true")
    parser.add_argument("--smoke_system", type=str, default="You are a Stratego assistant.")
    parser.add_argument("--smoke_user", type=str, default="Please output a legal move decision in fenced JSON.")
    parser.add_argument("--smoke_max_new_tokens", type=int, default=256)
    parser.add_argument("--max_memory_gpu_gib", type=int, default=0)
    parser.add_argument("--max_memory_cpu_gib", type=int, default=0)
    parser.add_argument("--offload_folder", type=str, default="")
    parser.add_argument("--pytorch_alloc_conf", type=str, default="expandable_segments:True")
    return parser.parse_args()


def load_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_messages_rows(path: Path, max_count: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in load_jsonl(path):
        messages = item.get("messages")
        if isinstance(messages, list) and len(messages) == 3:
            rows.append({"messages": messages})
        if max_count > 0 and len(rows) >= max_count:
            break
    return rows


def parse_target_modules(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def build_chat_text(tokenizer: Any, system: str, user: str) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return system + "\n" + user + "\n"


def has_fenced_json(text: str) -> bool:
    if "```json" not in text:
        return False
    if "```" not in text:
        return False
    start = text.find("```json")
    if start < 0:
        return False
    end = text.find("```", start + len("```json"))
    if end < 0:
        return False
    snippet = text[start + len("```json") : end].strip()
    return snippet.startswith("{") and snippet.endswith("}")


def count_trainable_params(model: torch.nn.Module) -> Tuple[int, int]:
    trainable = 0
    total = 0
    for p in model.parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total


class SFTMessagesDataset(Dataset):
    def __init__(self, tokenizer: Any, samples: List[Dict[str, Any]], seq_len: int):
        self.examples: List[Dict[str, torch.Tensor]] = []
        for sample in samples:
            messages = sample.get("messages")
            if not isinstance(messages, list) or len(messages) != 3:
                continue

            # 编码完整对话（含 assistant）
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            full_ids = tokenizer(
                full_text, truncation=True, max_length=seq_len,
                return_attention_mask=True, add_special_tokens=True
            )

            # 编码仅 prompt 部分（不含 assistant）
            prompt_messages = messages[:-1]  # system + user
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
            prompt_ids = tokenizer(
                prompt_text, truncation=True, max_length=seq_len
            )

            input_ids = torch.tensor(full_ids["input_ids"], dtype=torch.long)
            attention_mask = torch.tensor(full_ids["attention_mask"], dtype=torch.long)
            labels = input_ids.clone()

            # mask prompt 部分
            prompt_len = len(prompt_ids["input_ids"])
            labels[:prompt_len] = -100

            self.examples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            })

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.examples[idx]


class SFTDataCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        input_ids = pad_sequence(
            [f["input_ids"] for f in features],
            batch_first=True, padding_value=self.pad_token_id
        )
        attention_mask = pad_sequence(
            [f["attention_mask"] for f in features],
            batch_first=True, padding_value=0
        )
        labels = pad_sequence(
            [f["labels"] for f in features],
            batch_first=True, padding_value=-100
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def main() -> None:
    args = parse_args()
    if args.pytorch_alloc_conf and not os.environ.get("PYTORCH_ALLOC_CONF"):
        os.environ["PYTORCH_ALLOC_CONF"] = args.pytorch_alloc_conf
    set_seed(args.seed)
    random.seed(args.seed)

    model_id_or_path = args.model_name_or_path
    model_path_candidate = Path(model_id_or_path)
    model_load_target = str(model_path_candidate) if model_path_candidate.exists() else model_id_or_path
    train_file = Path(args.train_file)
    dev_file = Path(args.dev_file) if args.dev_file else None
    output_dir = Path(args.output_dir)
    report_file = Path(args.report_file) if args.report_file else None

    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_load_target,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_samples = load_messages_rows(train_file, args.max_train_samples)
    if not train_samples:
        raise ValueError("empty_train_samples")

    eval_samples: List[Dict[str, Any]] = []
    if dev_file is not None and dev_file.exists():
        eval_samples = load_messages_rows(dev_file, args.max_eval_samples)

    train_dataset = SFTMessagesDataset(tokenizer=tokenizer, samples=train_samples, seq_len=args.seq_len)
    if len(train_dataset) == 0:
        raise ValueError("empty_train_dataset_after_tokenize")

    eval_dataset = None
    if eval_samples:
        maybe_eval = SFTMessagesDataset(tokenizer=tokenizer, samples=eval_samples, seq_len=args.seq_len)
        if len(maybe_eval) > 0:
            eval_dataset = maybe_eval

    quantization_config = None
    use_4bit = not args.no_4bit
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        )

    model_load_kwargs: Dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
        "quantization_config": quantization_config,
    }

    max_memory: Dict[Any, str] = {}
    if args.max_memory_gpu_gib > 0:
        max_memory[0] = f"{args.max_memory_gpu_gib}GiB"
    if args.max_memory_cpu_gib > 0:
        max_memory["cpu"] = f"{args.max_memory_cpu_gib}GiB"

    if use_4bit:
        model_load_kwargs["device_map"] = "auto"
        if max_memory:
            model_load_kwargs["max_memory"] = max_memory
        if args.offload_folder:
            offload_dir = Path(args.offload_folder)
            offload_dir.mkdir(parents=True, exist_ok=True)
            model_load_kwargs["offload_folder"] = str(offload_dir)
    else:
        model_load_kwargs["device_map"] = None
        model_load_kwargs["low_cpu_mem_usage"] = False

    model = AutoModelForCausalLM.from_pretrained(
        model_load_target,
        **model_load_kwargs,
    )

    model.config.use_cache = False

    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.gradient_checkpointing)

    if args.adapter_path:
        # Curriculum: load existing adapter and continue training
        from peft import PeftModel as PeftModelLoad
        model = PeftModelLoad.from_pretrained(model, args.adapter_path, is_trainable=True)
    else:
        target_modules = parse_target_modules(args.target_modules)
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    collator = SFTDataCollator(pad_token_id=tokenizer.pad_token_id)

    has_eval = eval_dataset is not None
    eval_mode = "steps" if has_eval else "no"

    ta_sig = inspect.signature(TrainingArguments.__init__)
    ta_params = ta_sig.parameters

    ta_kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "do_train": True,
        "do_eval": has_eval,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": args.lr_scheduler_type,
        "optim": args.optim,
        "max_grad_norm": args.max_grad_norm,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "save_total_limit": 3,
        "bf16": args.bf16,
        "fp16": args.fp16,
        "tf32": args.tf32,
        "dataloader_num_workers": 0,
        "report_to": "none",
        "remove_unused_columns": False,
        "load_best_model_at_end": args.load_best_model_at_end if has_eval else False,
        "metric_for_best_model": args.metric_for_best_model if (args.load_best_model_at_end and has_eval) else None,
    }

    if "evaluation_strategy" in ta_params:
        ta_kwargs["evaluation_strategy"] = eval_mode
    elif "eval_strategy" in ta_params:
        ta_kwargs["eval_strategy"] = eval_mode

    training_args = TrainingArguments(**ta_kwargs)

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": collator,
    }

    trainer_sig = inspect.signature(Trainer.__init__)
    trainer_params = trainer_sig.parameters
    if "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    train_output = trainer.train()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    smoke_resp = ""
    smoke_ok = None
    if args.run_smoke_generate:
        prompt = build_chat_text(tokenizer, args.smoke_system, args.smoke_user)
        encoded = tokenizer(prompt, return_tensors="pt")
        encoded = {k: v.to(trainer.model.device) for k, v in encoded.items()}
        with torch.no_grad():
            gen_ids = trainer.model.generate(
                **encoded,
                max_new_tokens=args.smoke_max_new_tokens,
                do_sample=False,
                temperature=0.0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        full_text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
        smoke_resp = full_text[len(prompt) :] if full_text.startswith(prompt) else full_text
        smoke_ok = has_fenced_json(smoke_resp)

    trainable, total = count_trainable_params(trainer.model)
    ratio = (float(trainable) / float(total)) if total > 0 else 0.0

    report: Dict[str, Any] = {
        "model_name_or_path": model_id_or_path,
        "train_file": str(train_file),
        "dev_file": str(dev_file) if dev_file else "",
        "output_dir": str(output_dir),
        "seq_len": args.seq_len,
        "train_samples_raw": len(train_samples),
        "train_samples_tokenized": len(train_dataset),
        "eval_samples_raw": len(eval_samples),
        "eval_samples_tokenized": len(eval_dataset) if eval_dataset is not None else 0,
        "use_4bit": use_4bit,
        "gradient_checkpointing": args.gradient_checkpointing,
        "bf16": args.bf16,
        "fp16": args.fp16,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": target_modules if not args.adapter_path else "resumed_from_adapter",
        "trainable_params": trainable,
        "total_params": total,
        "trainable_ratio": ratio,
        "global_step": int(getattr(train_output, "global_step", 0)),
        "training_loss": float(getattr(train_output, "training_loss", math.nan)),
        "smoke_ran": args.run_smoke_generate,
        "smoke_has_fenced_json": smoke_ok,
    }

    if smoke_resp:
        report["smoke_response"] = smoke_resp

    if report_file is not None:
        report_file.parent.mkdir(parents=True, exist_ok=True)
        with report_file.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
