"""
Generate phase-level SFT training data for Point 2 experiments.

Reads filtered_taskc_n2_auto.jsonl and produces 5 variants, each keeping only
specific fields from the assistant response to test which supervision signal
teaches recursive reasoning most effectively.

Conditions:
  full            - all 4 fields (reasoning + perception + prediction + decision)
  decision_only   - only decision
  perception_only - only perception
  no_reasoning    - perception + prediction + decision (removes reasoning)
  reasoning_only  - only reasoning

Usage:
  python make_phase_sft.py --input_file data/filtered_taskc_n2_auto.jsonl \
      --output_dir data/phase_exp --seed 42
"""
import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple


CONDITIONS = {
    "full": ["reasoning", "perception", "prediction", "decision"],
    "decision_only": ["decision"],
    "perception_only": ["perception"],
    "no_reasoning": ["perception", "prediction", "decision"],
    "reasoning_only": ["reasoning"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dev_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_fields(assistant: Dict[str, Any], fields: List[str]) -> Dict[str, Any]:
    return {k: assistant[k] for k in fields if k in assistant}


def convert_to_messages(system: str, user: str, assistant_subset: Dict[str, Any]) -> Dict[str, Any]:
    assistant_text = "```json\n" + json.dumps(assistant_subset, ensure_ascii=False, indent=2) + "\n```"
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant_text},
        ]
    }


def split_data(rows: List[Any], dev_ratio: float, seed: int) -> Tuple[List[Any], List[Any]]:
    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    dev_count = max(1, int(round(len(shuffled) * dev_ratio)))
    dev_count = min(dev_count, len(shuffled) - 1)
    return shuffled[dev_count:], shuffled[:dev_count]


def dump_jsonl(path: Path, rows: List[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main():
    args = parse_args()
    input_path = Path(args.input_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_samples = load_jsonl(input_path)
    print(f"Loaded {len(raw_samples)} samples from {input_path}")

    report = {"input_file": str(input_path), "total_samples": len(raw_samples), "conditions": {}}

    for condition, fields in CONDITIONS.items():
        converted = []
        skipped = 0
        for sample in raw_samples:
            system = sample.get("system", "")
            user = sample.get("user", "")
            assistant = sample.get("assistant", {})

            if not isinstance(assistant, dict):
                skipped += 1
                continue

            subset = extract_fields(assistant, fields)
            if not subset:
                skipped += 1
                continue

            converted.append(convert_to_messages(system, user, subset))

        train_rows, dev_rows = split_data(converted, args.dev_ratio, args.seed)

        train_path = output_dir / f"{condition}_train.jsonl"
        dev_path = output_dir / f"{condition}_dev.jsonl"

        n_train = dump_jsonl(train_path, train_rows)
        n_dev = dump_jsonl(dev_path, dev_rows)

        report["conditions"][condition] = {
            "fields": fields,
            "converted": len(converted),
            "skipped": skipped,
            "train": n_train,
            "dev": n_dev,
        }
        print(f"  {condition}: train={n_train}, dev={n_dev} (skipped={skipped})")

    report_path = output_dir / "phase_exp_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
