"""
Evaluate a LoRA-finetuned model (or base model) on HI-TOM benchmark.

HI-TOM: 1200 narrative-based ToM questions across 5 orders (0-4, 240 each).
Each question asks about character beliefs at varying recursion depths.
Format: multiple-choice with 15 options (A-O), answer is a location name.

Usage:
  # Evaluate base model
  python eval_hitom.py --model_path /path/to/Qwen2.5-7B-Instruct \
      --hitom_file /path/to/Hi-ToM_data.json --output results_base.json

  # Evaluate LoRA model
  python eval_hitom.py --model_path /path/to/Qwen2.5-7B-Instruct \
      --adapter_path /path/to/lora_adapter \
      --hitom_file /path/to/Hi-ToM_data.json --output results_lora_n2.json

  # Evaluate base model with CoT
  python eval_hitom.py --model_path /path/to/Qwen2.5-7B-Instruct \
      --hitom_file /path/to/Hi-ToM_data.json --use_cot --output results_cot.json
"""
import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from peft import PeftModel
except ImportError:
    PeftModel = None


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model on HI-TOM benchmark")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to base model (e.g., Qwen2.5-7B-Instruct)")
    parser.add_argument("--adapter_path", type=str, default="",
                        help="Path to LoRA adapter (empty for base model)")
    parser.add_argument("--hitom_file", type=str, required=True,
                        help="Path to Hi-ToM_data.json")
    parser.add_argument("--output", type=str, required=True,
                        help="Output JSON file for results")
    parser.add_argument("--use_cot", action="store_true",
                        help="Use chain-of-thought prompting")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--use_4bit", action="store_true",
                        help="Load model in 4-bit quantization")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_hitom_data(hitom_file: str) -> Dict[int, List[Dict]]:
    """Load HI-TOM dataset organized by question_order (0-4)."""
    with open(hitom_file, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Handle both {"data": [...]} and [...] formats
    if isinstance(raw, dict) and "data" in raw:
        items = raw["data"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unexpected format in {hitom_file}")

    data_by_order: Dict[int, List[Dict]] = {i: [] for i in range(5)}
    for item in items:
        order = item.get("question_order", -1)
        if 0 <= order <= 4:
            data_by_order[order].append(item)

    total = sum(len(v) for v in data_by_order.values())
    print(f"Loaded HI-TOM: {total} questions total")
    for order, lst in data_by_order.items():
        print(f"  Order {order}: {len(lst)} questions")

    if total == 0:
        raise ValueError(f"No valid questions found in {hitom_file}")

    return data_by_order


def build_prompt(item: Dict, use_cot: bool = False) -> str:
    """Build evaluation prompt from HI-TOM item."""
    story = item["story"].strip()
    question = item["question"].strip()
    choices = item["choices"].strip()

    if use_cot:
        prompt = (
            f"Read the following story and answer the multiple-choice question. "
            f"Think step by step about what each character knows and believes based on "
            f"when they entered and exited rooms, and what movements they observed.\n\n"
            f"Story:\n{story}\n\n"
            f"Question: {question}\n"
            f"Choices: {choices}\n\n"
            f"Let's reason step by step, then give the final answer.\n"
            f"Answer:"
        )
    else:
        prompt = (
            f"Read the following story and answer the multiple-choice question.\n\n"
            f"Story:\n{story}\n\n"
            f"Question: {question}\n"
            f"Choices: {choices}\n\n"
            f"Answer with just the location name.\n"
            f"Answer:"
        )
    return prompt


def extract_answer(response: str) -> str:
    """Extract the answer (location name) from model response."""
    response = response.strip()

    # Pattern 1: Direct location match (e.g., "green_drawer")
    location_pattern = r'\b([a-z]+_[a-z_]+)\b'
    locations = re.findall(location_pattern, response)

    # Pattern 2: After "Answer:" or "answer is"
    answer_match = re.search(
        r'(?:answer\s*(?:is|:)\s*)([a-z]+_[a-z_]+)',
        response, re.IGNORECASE
    )
    if answer_match:
        return answer_match.group(1)

    # Pattern 3: Letter choice (A-O) followed by location
    letter_match = re.search(r'\b([A-O])\.\s*([a-z]+_[a-z_]+)', response)
    if letter_match:
        return letter_match.group(2)

    # Pattern 4: Just a letter choice
    letter_only = re.search(r'\b([A-O])\b', response)
    if letter_only:
        return letter_only.group(1)

    # Fallback: first location-like pattern found
    if locations:
        return locations[0]

    # Last resort: first line
    return response.split("\n")[0].strip()[:50]


def check_answer(predicted: str, item: Dict) -> bool:
    """Check if predicted answer matches ground truth."""
    ground_truth = item["answer"].strip().lower()
    pred = predicted.strip().lower()

    # Direct match
    if pred == ground_truth:
        return True

    # Containment
    if ground_truth in pred:
        return True

    # Handle letter-based answers: find which letter corresponds to ground truth
    choices_str = item.get("choices", "")
    # Parse choices like "A. blue_drawer, B. green_crate, ..."
    choice_map = {}
    for match in re.finditer(r'([A-O])\.\s*([a-z_]+)', choices_str):
        letter = match.group(1).lower()
        location = match.group(2).lower()
        choice_map[letter] = location
        choice_map[location] = letter

    # If pred is a letter, check if it maps to ground truth
    if pred in choice_map and choice_map[pred] == ground_truth:
        return True

    # If ground truth has a letter equivalent, check if pred matches
    if ground_truth in choice_map and pred == choice_map[ground_truth]:
        return True

    return False


def evaluate_model(model, tokenizer, data_by_order: Dict[int, List[Dict]],
                   args) -> Dict:
    """Run evaluation and return results."""
    results = {
        "per_order": {},
        "overall": {"correct": 0, "total": 0, "accuracy": 0.0},
        "predictions": [],
    }

    device = next(model.parameters()).device

    for order in range(5):
        items = data_by_order.get(order, [])
        if not items:
            continue

        correct = 0
        total = 0

        for i, item in enumerate(items):
            prompt_text = build_prompt(item, use_cot=args.use_cot)

            messages = [
                {"role": "system", "content": "You are a helpful assistant. Answer questions about stories by tracking character movements and beliefs."},
                {"role": "user", "content": prompt_text},
            ]

            chat_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            inputs = tokenizer(chat_text, return_tensors="pt", truncation=True,
                              max_length=2048)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
            response = tokenizer.decode(gen_ids, skip_special_tokens=True)

            predicted = extract_answer(response)
            is_correct = check_answer(predicted, item)

            if is_correct:
                correct += 1
            total += 1

            results["predictions"].append({
                "order": order,
                "index": i,
                "predicted": predicted,
                "ground_truth": item["answer"],
                "correct": is_correct,
                "full_response": response[:300],
            })

            if (i + 1) % 60 == 0:
                print(f"  Order {order}: {i+1}/{len(items)}, "
                      f"acc: {correct}/{total} = {correct/total:.3f}")

        accuracy = correct / total if total > 0 else 0.0
        results["per_order"][order] = {
            "correct": correct,
            "total": total,
            "accuracy": accuracy,
            "accuracy_pct": round(accuracy * 100, 2),
        }
        print(f"Order {order}: {correct}/{total} = {accuracy*100:.2f}%")

    # Overall
    total_correct = sum(r["correct"] for r in results["per_order"].values())
    total_total = sum(r["total"] for r in results["per_order"].values())
    overall_acc = total_correct / total_total if total_total > 0 else 0.0
    results["overall"] = {
        "correct": total_correct,
        "total": total_total,
        "accuracy": overall_acc,
        "accuracy_pct": round(overall_acc * 100, 2),
    }
    print(f"\nOverall: {total_correct}/{total_total} = {overall_acc*100:.2f}%")

    return results


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    print(f"Model: {args.model_path}")
    print(f"Adapter: {args.adapter_path or 'None (base model)'}")
    print(f"CoT: {args.use_cot}")
    print(f"4-bit: {args.use_4bit}")
    print()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"trust_remote_code": True}
    if args.use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["device_map"] = "auto"
        model_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(args.model_path, **model_kwargs)

    if args.adapter_path:
        if PeftModel is None:
            raise ImportError("peft not installed. Run: pip install peft")
        print(f"Loading LoRA adapter from: {args.adapter_path}")
        model = PeftModel.from_pretrained(model, args.adapter_path)

    model.eval()

    data_by_order = load_hitom_data(args.hitom_file)
    results = evaluate_model(model, tokenizer, data_by_order, args)

    results["metadata"] = {
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "use_cot": args.use_cot,
        "use_4bit": args.use_4bit,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_path}")
    print("\nSUMMARY:")
    print(f"{'Order':<8}{'Correct':<10}{'Total':<8}{'Accuracy':<10}")
    print("-" * 36)
    for order in sorted(results["per_order"].keys()):
        r = results["per_order"][order]
        print(f"{order:<8}{r['correct']:<10}{r['total']:<8}{r['accuracy_pct']:.2f}%")
    print("-" * 36)
    r = results["overall"]
    print(f"{'All':<8}{r['correct']:<10}{r['total']:<8}{r['accuracy_pct']:.2f}%")


if __name__ == "__main__":
    main()
