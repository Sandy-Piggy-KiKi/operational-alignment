"""
Representation Analysis v3: Generation-Level Analysis

The probing null result (v2) shows all models encode entity-location info equally.
The behavioral difference must be at the generation/readout level.

This script measures:
1. P(correct_answer): probability each model assigns to the correct answer token
2. Rank of correct answer in the model's probability distribution
3. Error pattern analysis: what wrong answers does each model prefer?

This directly tests: "Does perception training help the model READ OUT the correct
belief state more effectively during generation?"

Usage:
    python probing_analysis_v3.py --model_name base
    python probing_analysis_v3.py --model_name perception_only
    python probing_analysis_v3.py --model_name reasoning_only
    python probing_analysis_v3.py --mode analyze  (after all extractions)
"""

import argparse
import json
import os
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict

# ============== Configuration ==============
BASE_MODEL = "./models/Qwen2.5-7B-Instruct"
HITOM_PATH = "./data/Hi-ToM_data.json"
OUTPUT_DIR = "./probing_results_v3"

LORA_PATHS = {
    "base": None,
    "perception_only": "/dev/shm/old_checkpoints/phase_lora_perception_only",
    "reasoning_only": "/dev/shm/old_checkpoints/phase_lora_reasoning_only",
    # Fallback:
    # "perception_only": "/dev/shm/qwen_checkpoints/phase_lora_perception_only_seed123",
    # "reasoning_only": "/dev/shm/qwen_checkpoints/phase_lora_reasoning_only_seed123",
}

BATCH_SIZE = 4
MAX_SEQ_LEN = 2048


def load_hitom_data(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return raw["data"] if "data" in raw else raw


def parse_choices(choices_str):
    """Parse 'A. loc1, B. loc2, ..., O. loc15' into list of location names."""
    choices = []
    parts = choices_str.split(", ")
    for part in parts:
        # Format: "A. green_drawer"
        if ". " in part:
            choices.append(part.split(". ", 1)[1].strip())
    return choices


def build_prompt(item):
    """Build the evaluation prompt (same as eval_hitom.py)."""
    story = item["story"]
    question = item["question"]
    choices = item["choices"]
    prompt = (
        f"Read the following story and answer the question. "
        f"Reply with ONLY the location name, nothing else.\n\n"
        f"Story:\n{story}\n\n"
        f"Question: {question}\n\n"
        f"Choices: {choices}\n\n"
        f"Answer:"
    )
    return prompt


def extract_logits(model_name):
    """For each HI-TOM item, get the model's probability over answer choices."""
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    print(f"\n{'='*60}")
    print(f"Extracting generation probabilities for: {model_name}")
    print(f"{'='*60}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    lora_path = LORA_PATHS.get(model_name)
    if lora_path:
        if not os.path.exists(lora_path):
            print(f"ERROR: LoRA path not found: {lora_path}")
            return
        print(f"Loading LoRA from: {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
        model = model.merge_and_unload()

    model.eval()

    items = load_hitom_data(HITOM_PATH)
    print(f"Total items: {len(items)}")

    results = []

    for i, item in enumerate(items):
        prompt = build_prompt(item)
        choices = parse_choices(item["choices"])
        correct_answer = item["answer"]

        # Tokenize prompt
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                          max_length=MAX_SEQ_LEN).to(model.device)

        with torch.no_grad():
            outputs = model(**inputs)
            # Get logits at the last position (next token prediction)
            last_logits = outputs.logits[0, -1, :]  # (vocab_size,)
            probs = torch.softmax(last_logits, dim=0)

        # For each choice, get the probability of its first token
        choice_probs = {}
        for choice in choices:
            # Tokenize just the choice (first token is what model would generate)
            choice_tokens = tokenizer.encode(choice, add_special_tokens=False)
            if len(choice_tokens) > 0:
                first_token_id = choice_tokens[0]
                choice_probs[choice] = probs[first_token_id].item()

        # Also get full-sequence probability for each choice (more accurate)
        # Score each choice by the avg log-prob of all its tokens
        choice_scores = {}
        for choice in choices:
            choice_tokens = tokenizer.encode(choice, add_special_tokens=False)
            if len(choice_tokens) == 0:
                continue
            # Concatenate prompt + choice
            full_input = tokenizer(prompt + " " + choice, return_tensors="pt",
                                  truncation=True, max_length=MAX_SEQ_LEN).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                full_output = model(**full_input)
                # Get log-probs for each token in the choice
                logits = full_output.logits[0, prompt_len-1:-1, :]  # positions predicting choice tokens
                log_probs = torch.log_softmax(logits, dim=-1)

                # Get the actual choice token ids in the full sequence
                choice_token_ids = full_input["input_ids"][0, prompt_len:]
                token_log_probs = []
                for t, tid in enumerate(choice_token_ids):
                    if t < log_probs.shape[0]:
                        token_log_probs.append(log_probs[t, tid].item())

                if token_log_probs:
                    choice_scores[choice] = np.mean(token_log_probs)

        # Rank the correct answer
        sorted_by_first_token = sorted(choice_probs.items(), key=lambda x: -x[1])
        sorted_by_sequence = sorted(choice_scores.items(), key=lambda x: -x[1])

        rank_first_token = next(
            (idx + 1 for idx, (c, _) in enumerate(sorted_by_first_token) if c == correct_answer),
            len(choices) + 1
        )
        rank_sequence = next(
            (idx + 1 for idx, (c, _) in enumerate(sorted_by_sequence) if c == correct_answer),
            len(choices) + 1
        )

        # Get model's top prediction
        top_pred_first = sorted_by_first_token[0][0] if sorted_by_first_token else "N/A"
        top_pred_seq = sorted_by_sequence[0][0] if sorted_by_sequence else "N/A"

        result = {
            "sample_id": item["sample_id"],
            "order": item["question_order"],
            "deception": item["deception"],
            "story_length": item["story_length"],
            "correct_answer": correct_answer,
            "prob_correct_first_token": choice_probs.get(correct_answer, 0.0),
            "prob_correct_sequence": np.exp(choice_scores.get(correct_answer, -100)),
            "rank_first_token": rank_first_token,
            "rank_sequence": rank_sequence,
            "top_pred_first": top_pred_first,
            "top_pred_seq": top_pred_seq,
            "correct_first": top_pred_first == correct_answer,
            "correct_seq": top_pred_seq == correct_answer,
            "all_probs_first": choice_probs,
            "all_scores_seq": choice_scores,
        }
        results.append(result)

        if (i + 1) % 50 == 0:
            # Running stats
            recent = results[-50:]
            recent_o34 = [r for r in recent if r["order"] in [3, 4]]
            if recent_o34:
                acc = np.mean([r["correct_seq"] for r in recent_o34])
                avg_rank = np.mean([r["rank_sequence"] for r in recent_o34])
                print(f"  [{i+1}/{len(items)}] Recent O3-O4: acc={acc:.1%}, avg_rank={avg_rank:.1f}", flush=True)
            else:
                print(f"  [{i+1}/{len(items)}] processed", flush=True)

    # Save
    save_path = os.path.join(OUTPUT_DIR, f"logit_analysis_{model_name}.json")
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {save_path}")

    # Quick summary
    for order in range(5):
        order_items = [r for r in results if r["order"] == order]
        acc = np.mean([r["correct_seq"] for r in order_items])
        avg_rank = np.mean([r["rank_sequence"] for r in order_items])
        avg_prob = np.mean([r["prob_correct_sequence"] for r in order_items])
        print(f"  O{order}: acc={acc:.1%}, avg_rank={avg_rank:.2f}, avg_P(correct)={avg_prob:.4f}")

    del model
    torch.cuda.empty_cache()


def analyze_results():
    """Compare generation-level metrics across models."""
    print(f"\n{'='*60}")
    print("Generation-Level Analysis: Comparing Models")
    print(f"{'='*60}\n")

    # Load all available results
    models_data = {}
    for name in ["base", "perception_only", "reasoning_only"]:
        path = os.path.join(OUTPUT_DIR, f"logit_analysis_{name}.json")
        if os.path.exists(path):
            with open(path) as f:
                models_data[name] = json.load(f)

    if len(models_data) < 2:
        print("Need at least 2 models. Run extraction first.")
        return

    print(f"Models loaded: {list(models_data.keys())}\n")

    # ==============================
    # 1. Accuracy by order (sequence scoring)
    # ==============================
    print("="*60)
    print("1. ACCURACY BY ORDER (sequence probability scoring)")
    print("="*60)
    print(f"{'Order':<8}" + "".join(f"{m:<20}" for m in models_data.keys()))
    print("-" * 68)
    for order in range(5):
        row = f"O{order:<7}"
        for name, data in models_data.items():
            items = [r for r in data if r["order"] == order]
            acc = np.mean([r["correct_seq"] for r in items])
            row += f"{acc*100:.1f}%{'':>14}"
        print(row)

    # Overall
    row = f"{'All':<8}"
    for name, data in models_data.items():
        acc = np.mean([r["correct_seq"] for r in data])
        row += f"{acc*100:.1f}%{'':>14}"
    print(row)

    # ==============================
    # 2. Average P(correct) by order
    # ==============================
    print(f"\n{'='*60}")
    print("2. AVERAGE P(correct answer) BY ORDER")
    print("="*60)
    print(f"{'Order':<8}" + "".join(f"{m:<20}" for m in models_data.keys()))
    print("-" * 68)
    for order in range(5):
        row = f"O{order:<7}"
        for name, data in models_data.items():
            items = [r for r in data if r["order"] == order]
            avg_p = np.mean([r["prob_correct_sequence"] for r in items])
            row += f"{avg_p:.4f}{'':>14}"
        print(row)

    # ==============================
    # 3. Average rank of correct answer
    # ==============================
    print(f"\n{'='*60}")
    print("3. AVERAGE RANK OF CORRECT ANSWER (lower = better)")
    print("="*60)
    print(f"{'Order':<8}" + "".join(f"{m:<20}" for m in models_data.keys()))
    print("-" * 68)
    for order in range(5):
        row = f"O{order:<7}"
        for name, data in models_data.items():
            items = [r for r in data if r["order"] == order]
            avg_rank = np.mean([r["rank_sequence"] for r in items])
            row += f"{avg_rank:.2f}{'':>16}"
        print(row)

    # ==============================
    # 4. Confidence on WRONG answers (when model is wrong at O3-O4)
    # ==============================
    print(f"\n{'='*60}")
    print("4. CONFIDENCE ANALYSIS (O3-O4 only)")
    print("="*60)
    for name, data in models_data.items():
        o34_items = [r for r in data if r["order"] in [3, 4]]
        correct_items = [r for r in o34_items if r["correct_seq"]]
        wrong_items = [r for r in o34_items if not r["correct_seq"]]

        p_when_correct = np.mean([r["prob_correct_sequence"] for r in correct_items]) if correct_items else 0
        p_when_wrong = np.mean([r["prob_correct_sequence"] for r in wrong_items]) if wrong_items else 0

        print(f"\n  {name}:")
        print(f"    Correct: {len(correct_items)}/{len(o34_items)} ({len(correct_items)/len(o34_items)*100:.1f}%)")
        print(f"    P(correct) when right: {p_when_correct:.4f}")
        print(f"    P(correct) when wrong: {p_when_wrong:.4f}")
        print(f"    Calibration gap: {p_when_correct - p_when_wrong:.4f}")

    # ==============================
    # 5. Error pattern analysis: What wrong answers do models prefer?
    # ==============================
    print(f"\n{'='*60}")
    print("5. ERROR PATTERN ANALYSIS (O3-O4)")
    print("="*60)
    print("Do reasoning models make 'shallow' errors (answering as if lower order)?")

    for name, data in models_data.items():
        print(f"\n  {name}:")
        o34_wrong = [r for r in data if r["order"] in [3, 4] and not r["correct_seq"]]
        if not o34_wrong:
            print("    No errors!")
            continue

        # Count how often the wrong answer matches a different order's correct answer
        # We'd need ground truth for other orders on the same story to do this properly
        # Instead, count the top wrong answer frequency
        wrong_answers = defaultdict(int)
        for r in o34_wrong:
            wrong_answers[r["top_pred_seq"]] += 1

        # Top 5 wrong answers
        sorted_wrong = sorted(wrong_answers.items(), key=lambda x: -x[1])[:5]
        print(f"    Total errors: {len(o34_wrong)}")
        print(f"    Top wrong answers:")
        for ans, count in sorted_wrong:
            print(f"      '{ans}': {count} times ({count/len(o34_wrong)*100:.1f}%)")

    # ==============================
    # 6. Entropy of prediction distribution
    # ==============================
    print(f"\n{'='*60}")
    print("6. PREDICTION ENTROPY (O3-O4) — lower = more confident")
    print("="*60)

    for name, data in models_data.items():
        o34_items = [r for r in data if r["order"] in [3, 4]]
        entropies = []
        for r in o34_items:
            scores = r.get("all_scores_seq", {})
            if not scores:
                continue
            # Convert log-scores to probabilities
            log_vals = np.array(list(scores.values()))
            probs = np.exp(log_vals)
            probs = probs / probs.sum()  # normalize
            # Compute entropy
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            entropies.append(entropy)

        if entropies:
            print(f"  {name}: mean entropy = {np.mean(entropies):.3f} ± {np.std(entropies):.3f}")

    # ==============================
    # 7. Statistical tests
    # ==============================
    print(f"\n{'='*60}")
    print("7. STATISTICAL SIGNIFICANCE (O3-O4)")
    print("="*60)

    if "perception_only" in models_data and "reasoning_only" in models_data:
        from scipy import stats

        perc_o34 = [r for r in models_data["perception_only"] if r["order"] in [3, 4]]
        reas_o34 = [r for r in models_data["reasoning_only"] if r["order"] in [3, 4]]

        # Compare P(correct)
        perc_probs = [r["prob_correct_sequence"] for r in perc_o34]
        reas_probs = [r["prob_correct_sequence"] for r in reas_o34]
        t_stat, p_val = stats.ttest_ind(perc_probs, reas_probs)
        print(f"\n  P(correct) at O3-O4:")
        print(f"    Perception: {np.mean(perc_probs):.4f} ± {np.std(perc_probs):.4f}")
        print(f"    Reasoning:  {np.mean(reas_probs):.4f} ± {np.std(reas_probs):.4f}")
        print(f"    t={t_stat:.3f}, p={p_val:.6f}")

        # Compare rank
        perc_ranks = [r["rank_sequence"] for r in perc_o34]
        reas_ranks = [r["rank_sequence"] for r in reas_o34]
        u_stat, p_val_u = stats.mannwhitneyu(perc_ranks, reas_ranks, alternative='less')
        print(f"\n  Rank of correct answer at O3-O4 (lower=better):")
        print(f"    Perception: {np.mean(perc_ranks):.2f} ± {np.std(perc_ranks):.2f}")
        print(f"    Reasoning:  {np.mean(reas_ranks):.2f} ± {np.std(reas_ranks):.2f}")
        print(f"    Mann-Whitney U={u_stat:.0f}, p={p_val_u:.6f} (one-sided: perc < reas)")

        # Compare accuracy (McNemar's test)
        perc_correct = np.array([r["correct_seq"] for r in perc_o34])
        reas_correct = np.array([r["correct_seq"] for r in reas_o34])

        # Items where they disagree
        both_right = np.sum(perc_correct & reas_correct)
        perc_only = np.sum(perc_correct & ~reas_correct)
        reas_only = np.sum(~perc_correct & reas_correct)
        both_wrong = np.sum(~perc_correct & ~reas_correct)

        print(f"\n  Disagreement table (O3-O4):")
        print(f"    Both correct: {both_right}")
        print(f"    Perception-only correct: {perc_only}")
        print(f"    Reasoning-only correct: {reas_only}")
        print(f"    Both wrong: {both_wrong}")
        print(f"    Ratio (perc-only / reas-only): {perc_only/max(reas_only,1):.2f}×")

    # Save summary
    summary = {
        "models": list(models_data.keys()),
        "accuracy_by_order": {},
        "avg_prob_correct_by_order": {},
        "avg_rank_by_order": {},
    }
    for order in range(5):
        for name, data in models_data.items():
            items = [r for r in data if r["order"] == order]
            if f"O{order}" not in summary["accuracy_by_order"]:
                summary["accuracy_by_order"][f"O{order}"] = {}
                summary["avg_prob_correct_by_order"][f"O{order}"] = {}
                summary["avg_rank_by_order"][f"O{order}"] = {}
            summary["accuracy_by_order"][f"O{order}"][name] = np.mean([r["correct_seq"] for r in items])
            summary["avg_prob_correct_by_order"][f"O{order}"][name] = float(np.mean([r["prob_correct_sequence"] for r in items]))
            summary["avg_rank_by_order"][f"O{order}"][name] = float(np.mean([r["rank_sequence"] for r in items]))

    save_path = os.path.join(OUTPUT_DIR, "generation_analysis_summary.json")
    with open(save_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n\nSummary saved to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["extract", "analyze"], default="extract")
    parser.add_argument("--model_name", type=str, default="base")
    args = parser.parse_args()

    if args.mode == "extract":
        extract_logits(args.model_name)
    elif args.mode == "analyze":
        analyze_results()
