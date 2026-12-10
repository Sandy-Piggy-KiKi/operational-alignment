"""
Diagnose whether the base-beats-finetune HI-TOM result is a format artifact.

For each condition, inspect the model's raw responses and classify them:
  - json_like:  response contains '{' or '```' (model fell back to Stratego JSON style)
  - has_location: response contains a location-name pattern (snake_case word)
  - empty: response is empty/whitespace
  - other

Also recomputes accuracy and breaks down correctness by response style,
so we can see if wrong answers correlate with JSON-style output.
"""
import json
import re
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

CONDITIONS = [
    "base",
    "lora_full",
    "lora_no_reasoning",
    "lora_reasoning_only",
    "lora_perception_only",
    "lora_decision_only",
]

LOCATION_RE = re.compile(r'\b[a-z]+_[a-z_]+\b')
LETTER_RE = re.compile(r'\b[A-O]\b')


def classify(resp: str) -> str:
    s = resp.strip()
    if not s:
        return "empty"
    if "{" in s or "```" in s or '"move"' in s or '"decision"' in s:
        return "json_like"
    if LOCATION_RE.search(s):
        return "has_location"
    if LETTER_RE.search(s):
        return "letter_only"
    return "other"


def main():
    print(f"{'condition':<24}{'json%':<8}{'loc%':<8}{'letter%':<9}{'empty%':<8}{'other%':<8}{'acc%':<7}")
    print("-" * 72)

    summary = {}
    for cond in CONDITIONS:
        path = RESULTS_DIR / f"hitom_{cond}.json"
        if not path.exists():
            print(f"{cond:<24}MISSING")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        preds = data["predictions"]
        n = len(preds)

        counts = {"json_like": 0, "has_location": 0, "letter_only": 0, "empty": 0, "other": 0}
        # accuracy split by style
        acc_by_style = {k: [0, 0] for k in counts}  # [correct, total]

        for p in preds:
            resp = p.get("full_response", "")
            style = classify(resp)
            counts[style] += 1
            acc_by_style[style][1] += 1
            if p.get("correct"):
                acc_by_style[style][0] += 1

        overall_acc = data["overall"]["accuracy_pct"]
        summary[cond] = {"counts": counts, "n": n, "acc_by_style": acc_by_style,
                         "overall_acc": overall_acc}

        def pct(x):
            return f"{100*x/n:.1f}"

        print(f"{cond:<24}{pct(counts['json_like']):<8}{pct(counts['has_location']):<8}"
              f"{pct(counts['letter_only']):<9}{pct(counts['empty']):<8}"
              f"{pct(counts['other']):<8}{overall_acc:<7}")

    # Detailed: accuracy by style for each condition
    print("\n\n=== Accuracy by response style (correct/total) ===")
    for cond in CONDITIONS:
        if cond not in summary:
            continue
        print(f"\n{cond}:")
        for style, (c, t) in summary[cond]["acc_by_style"].items():
            if t > 0:
                print(f"  {style:<16}: {c}/{t} = {100*c/t:.1f}%")

    # Show 3 sample responses per condition for eyeballing
    print("\n\n=== Sample responses (first 2 from each condition) ===")
    for cond in CONDITIONS:
        path = RESULTS_DIR / f"hitom_{cond}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"\n----- {cond} -----")
        for p in data["predictions"][:2]:
            resp = p.get("full_response", "").replace("\n", "\\n")
            print(f"  [O{p['order']}] gt={p['ground_truth']!r} pred={p['predicted']!r} "
                  f"correct={p['correct']}")
            print(f"      resp: {resp[:200]}")


if __name__ == "__main__":
    main()
