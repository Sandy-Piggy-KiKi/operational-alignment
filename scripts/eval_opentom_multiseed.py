"""
Evaluate multiple LoRA seeds on OpenToM via vLLM API.
Runs perception_only / reasoning_only / full × seed 123/456.

Usage:
    python eval_opentom_multiseed.py
"""
import json
import time
from pathlib import Path
import os
from openai import OpenAI

# Config — set USE_LOCAL=True when running on the GPU machine itself
USE_LOCAL = False
API_BASE = os.environ.get("API_BASE_URL", "http://localhost:6006/v1")
API_KEY = "EMPTY"

# 6 conditions to evaluate
MODELS = [
    ("perception_only_seed123", "perception_only", 123),
    ("perception_only_seed456", "perception_only", 456),
    ("reasoning_only_seed123", "reasoning_only", 123),
    ("reasoning_only_seed456", "reasoning_only", 456),
    ("full_seed123", "full", 123),
    ("full_seed456", "full", 456),
]

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "OpenToM-main" / "OpenToM-main" / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "train_7.3" / "results"


def load_opentom():
    meta = json.loads((DATA_DIR / "opentom_data" / "meta_data.json").read_text(encoding="utf-8"))
    stories = {sid: info["plot"] for sid, info in meta.items()}
    questions_fo = json.loads((DATA_DIR / "opentom_data" / "location_fg_fo_new.json").read_text(encoding="utf-8"))
    questions_so = json.loads((DATA_DIR / "opentom_data" / "location_fg_so_new.json").read_text(encoding="utf-8"))
    return stories, questions_fo, questions_so


def build_prompt(story, question):
    return (
        f"Read the following story and answer the question.\n\n"
        f"Story:\n{story}\n\n"
        f"Question: {question}\n\n"
        f"Answer with just the location name (e.g., 'basket', 'a donation bin'). "
        f"If the answer is a yes/no, answer Yes or No.\n"
        f"Answer:"
    )


def check_answer(predicted, gold):
    pred = predicted.strip().lower().rstrip(".")
    gold_l = gold.strip().lower()
    if pred == gold_l:
        return True
    if gold_l in pred:
        return True
    if pred in gold_l:
        return True
    if gold_l in ["yes", "no"]:
        if gold_l == "yes" and any(w in pred for w in ["yes", "correct", "true"]):
            return True
        if gold_l == "no" and any(w in pred for w in ["no", "not", "false"]):
            if "now" not in pred:
                return True
    return False


def evaluate_model(client, model_name, stories, questions, label):
    correct = 0
    total = 0
    errors = 0
    total_items = sum(len(items) for sid, items in questions.items() if sid in stories)

    story_ids = list(questions.keys())
    for story_id in story_ids:
        if story_id not in stories:
            continue
        story = stories[story_id]
        items = questions[story_id]

        for item in items:
            question = item["question"]
            gold = item["answer"]
            prompt = build_prompt(story, question)

            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant. Answer questions about stories by tracking character movements and beliefs."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=50,
                    temperature=0,
                )
                predicted = resp.choices[0].message.content.strip()
            except Exception as e:
                errors += 1
                predicted = ""

            is_correct = check_answer(predicted, gold)
            if is_correct:
                correct += 1
            total += 1

            if total % 100 == 0:
                print(f"    [{label}] {total}/{total_items} ({100*total//total_items}%) acc={100*correct/total:.1f}%", flush=True)

    acc = 100 * correct / total if total > 0 else 0
    print(f"  {label}: {correct}/{total} = {acc:.1f}% (errors={errors})")
    return {"correct": correct, "total": total, "accuracy_pct": round(acc, 2), "errors": errors}


def main():
    print("Loading OpenToM data...")
    stories, questions_fo, questions_so = load_opentom()
    print(f"  Stories: {len(stories)}, FO: {sum(len(v) for v in questions_fo.values())}, SO: {sum(len(v) for v in questions_so.values())}")

    client = OpenAI(api_key=API_KEY, base_url=API_BASE)

    # Verify API is reachable
    print("\nChecking API connection...")
    try:
        models = client.models.list()
        print(f"  Connected. Available models: {[m.id for m in models.data]}")
    except Exception as e:
        print(f"  ERROR: Cannot connect to API at {API_BASE}")
        print(f"  {e}")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for model_name, condition, seed in MODELS:
        print(f"\n{'='*60}")
        print(f"  Evaluating: {condition} seed={seed} (model={model_name})")
        print(f"{'='*60}")

        start_time = time.time()

        fo_result = evaluate_model(client, model_name, stories, questions_fo, "First-Order")
        so_result = evaluate_model(client, model_name, stories, questions_so, "Second-Order")

        total_correct = fo_result["correct"] + so_result["correct"]
        total_total = fo_result["total"] + so_result["total"]
        overall_acc = round(100 * total_correct / total_total, 2) if total_total > 0 else 0

        result = {
            "condition": condition,
            "seed": seed,
            "model_name": model_name,
            "first_order": fo_result,
            "second_order": so_result,
            "overall": {
                "correct": total_correct,
                "total": total_total,
                "accuracy_pct": overall_acc
            }
        }

        # Save individual result file
        out_path = RESULTS_DIR / f"opentom_{condition}_seed{seed}.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

        elapsed = time.time() - start_time
        print(f"  Overall: {overall_acc:.1f}% | Time: {elapsed:.0f}s")
        print(f"  Saved: {out_path.name}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"{'Condition':<25} {'FO':>8} {'SO':>8} {'Overall':>8}")
    print(f"{'-'*60}")
    for model_name, condition, seed in MODELS:
        path = RESULTS_DIR / f"opentom_{condition}_seed{seed}.json"
        if path.exists():
            r = json.loads(path.read_text(encoding="utf-8"))
            print(f"{condition}_seed{seed:<10} {r['first_order']['accuracy_pct']:>7.1f}% {r['second_order']['accuracy_pct']:>7.1f}% {r['overall']['accuracy_pct']:>7.1f}%")
    print(f"{'='*60}")
    print("\nDone! All results saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
