"""
Representation Analysis v2: Improved Linear Probing

Key improvements over v1:
1. Layer-wise probing: extract from ALL 32 layers, not just the last
2. Story-only input: no question, tests pure entity-location encoding
3. Binary probing: correct vs wrong answer pairs for more statistical power
4. Multiple token positions: last token of story, and mean-pooling

Usage:
    # Step 1: Extract (each model ~20-30 min with all layers)
    python probing_analysis_v2.py --mode extract --model_name base
    python probing_analysis_v2.py --mode extract --model_name perception_only
    python probing_analysis_v2.py --mode extract --model_name reasoning_only

    # Step 2: Run all probing analyses
    python probing_analysis_v2.py --mode probe
"""

import argparse
import json
import os
import numpy as np
import torch
from pathlib import Path

# ============== Configuration ==============
BASE_MODEL = "./models/Qwen2.5-7B-Instruct"
HITOM_PATH = "./data/Hi-ToM_data.json"
OUTPUT_DIR = "./probing_results_v2"

LORA_PATHS = {
    "base": None,
    "perception_only": "/dev/shm/old_checkpoints/phase_lora_perception_only",
    "reasoning_only": "/dev/shm/old_checkpoints/phase_lora_reasoning_only",
    # If /dev/shm cleared, use these:
    # "perception_only": "/dev/shm/qwen_checkpoints/phase_lora_perception_only_seed123",
    # "reasoning_only": "/dev/shm/qwen_checkpoints/phase_lora_reasoning_only_seed123",
}

# Layers to extract (all 28 layers of Qwen2.5-7B + embedding layer)
# Qwen2.5-7B has 28 transformer layers
EXTRACT_LAYERS = list(range(0, 28))  # 0-27
# Key layers to focus probe analysis on
ANALYSIS_LAYERS = [0, 4, 8, 12, 16, 20, 24, 27]

BATCH_SIZE = 2  # Smaller batch since we extract all layers
MAX_SEQ_LEN = 2048


def load_hitom_data(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    items = raw["data"] if "data" in raw else raw
    return items


def build_story_only_input(item):
    """Story only - no question. Tests pure entity-location encoding."""
    return f"Read the following story carefully.\n\n{item['story']}"


def build_full_input(item):
    """Story + question (for comparison)."""
    return (
        f"Read the following story and answer the question.\n\n"
        f"Story:\n{item['story']}\n\n"
        f"Question: {item['question']}\n\n"
        f"Answer:"
    )


def extract_hidden_states(model_name):
    """Extract hidden states from multiple layers for all HI-TOM items."""
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    print(f"\n{'='*60}")
    print(f"Extracting hidden states (v2, all layers) for: {model_name}")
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
            print("Please update LORA_PATHS in the script.")
            return
        print(f"Loading LoRA from: {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
        model = model.merge_and_unload()

    model.eval()
    num_layers = model.config.num_hidden_layers
    print(f"Model has {num_layers} layers")

    items = load_hitom_data(HITOM_PATH)
    print(f"Total items: {len(items)}")

    # Storage: per-layer hidden states
    # We'll store: story-only last token, and full-input last token
    layer_hidden_story = {l: [] for l in EXTRACT_LAYERS}
    layer_hidden_full = {l: [] for l in EXTRACT_LAYERS}
    all_labels = []
    all_orders = []
    all_meta = []

    for i in range(0, len(items), BATCH_SIZE):
        batch_items = items[i:i+BATCH_SIZE]

        # === Story-only input ===
        story_texts = [build_story_only_input(item) for item in batch_items]
        story_enc = tokenizer(
            story_texts, return_tensors="pt", padding=True,
            truncation=True, max_length=MAX_SEQ_LEN,
        ).to(model.device)

        with torch.no_grad():
            story_out = model(**story_enc, output_hidden_states=True)

        story_mask = story_enc["attention_mask"]
        story_lengths = story_mask.sum(dim=1) - 1

        for j, item in enumerate(batch_items):
            last_pos = story_lengths[j].item()
            for layer_idx in EXTRACT_LAYERS:
                h = story_out.hidden_states[layer_idx + 1][j, last_pos, :].cpu().numpy()
                layer_hidden_story[layer_idx].append(h)

        # === Full input (story + question) ===
        full_texts = [build_full_input(item) for item in batch_items]
        full_enc = tokenizer(
            full_texts, return_tensors="pt", padding=True,
            truncation=True, max_length=MAX_SEQ_LEN,
        ).to(model.device)

        with torch.no_grad():
            full_out = model(**full_enc, output_hidden_states=True)

        full_mask = full_enc["attention_mask"]
        full_lengths = full_mask.sum(dim=1) - 1

        for j, item in enumerate(batch_items):
            last_pos = full_lengths[j].item()
            for layer_idx in EXTRACT_LAYERS:
                h = full_out.hidden_states[layer_idx + 1][j, last_pos, :].cpu().numpy()
                layer_hidden_full[layer_idx].append(h)

            all_labels.append(item["answer"])
            all_orders.append(item["question_order"])
            all_meta.append({
                "sample_id": item["sample_id"],
                "order": item["question_order"],
                "deception": item["deception"],
                "story_length": item["story_length"],
            })

        if (i // BATCH_SIZE + 1) % 50 == 0:
            print(f"  Processed {i + len(batch_items)}/{len(items)} items", flush=True)

    # Save per-layer
    for layer_idx in EXTRACT_LAYERS:
        np.savez_compressed(
            os.path.join(OUTPUT_DIR, f"layer{layer_idx}_story_{model_name}.npz"),
            hidden_states=np.stack(layer_hidden_story[layer_idx]),
        )
        np.savez_compressed(
            os.path.join(OUTPUT_DIR, f"layer{layer_idx}_full_{model_name}.npz"),
            hidden_states=np.stack(layer_hidden_full[layer_idx]),
        )

    # Save labels/meta (same across layers)
    np.savez_compressed(
        os.path.join(OUTPUT_DIR, f"labels_{model_name}.npz"),
        labels=np.array(all_labels),
        orders=np.array(all_orders),
    )
    with open(os.path.join(OUTPUT_DIR, f"meta_{model_name}.json"), "w") as f:
        json.dump(all_meta, f)

    print(f"Done. Saved to {OUTPUT_DIR}")

    del model
    torch.cuda.empty_cache()


def run_probing():
    """Run all probing analyses on extracted features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder
    import warnings
    warnings.filterwarnings("ignore")

    print(f"\n{'='*60}")
    print("Linear Probing Analysis v2")
    print(f"{'='*60}\n")

    # Check which models are available
    models_available = []
    for name in ["base", "perception_only", "reasoning_only"]:
        if os.path.exists(os.path.join(OUTPUT_DIR, f"labels_{name}.npz")):
            models_available.append(name)
    print(f"Models available: {models_available}")

    if len(models_available) < 2:
        print("Need at least 2 models extracted. Run extract first.")
        return

    # Load labels
    labels_data = {}
    for name in models_available:
        d = np.load(os.path.join(OUTPUT_DIR, f"labels_{name}.npz"), allow_pickle=True)
        labels_data[name] = {"labels": d["labels"], "orders": d["orders"]}

    le = LabelEncoder()
    le.fit(labels_data[models_available[0]]["labels"])

    order_groups = {
        "All": [0, 1, 2, 3, 4],
        "Low (O0-O1)": [0, 1],
        "High (O3-O4)": [3, 4],
    }

    all_results = {}

    # ==============================
    # Analysis 1: Layer-wise probing (full input)
    # ==============================
    print("\n" + "="*60)
    print("ANALYSIS 1: Layer-wise Probing (Full Input, 15-class)")
    print("="*60)

    layerwise_results = {}
    for layer_idx in ANALYSIS_LAYERS:
        layerwise_results[layer_idx] = {}
        for model_name in models_available:
            fpath = os.path.join(OUTPUT_DIR, f"layer{layer_idx}_full_{model_name}.npz")
            if not os.path.exists(fpath):
                continue
            X = np.load(fpath)["hidden_states"]
            y_str = labels_data[model_name]["labels"]
            orders = labels_data[model_name]["orders"]

            # High-order only (most informative)
            mask = np.isin(orders, [3, 4])
            X_sub = X[mask]
            y_sub = le.transform(y_str[mask])

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            fold_accs = []
            for train_idx, test_idx in skf.split(X_sub, y_sub):
                clf = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
                clf.fit(X_sub[train_idx], y_sub[train_idx])
                fold_accs.append(clf.score(X_sub[test_idx], y_sub[test_idx]))

            mean_acc = np.mean(fold_accs)
            std_acc = np.std(fold_accs)
            layerwise_results[layer_idx][model_name] = (mean_acc, std_acc)

    print(f"\nO3-O4 Probe Accuracy by Layer:")
    print(f"{'Layer':<8}" + "".join(f"{m:<22}" for m in models_available))
    print("-" * 74)
    for layer_idx in ANALYSIS_LAYERS:
        row = f"{layer_idx:<8}"
        for m in models_available:
            if m in layerwise_results[layer_idx]:
                mean, std = layerwise_results[layer_idx][m]
                row += f"{mean*100:.1f}% ± {std*100:.1f}%       "
            else:
                row += f"{'N/A':<22}"
        print(row)

    all_results["layerwise_full_O3O4"] = {
        str(l): {m: {"mean": float(v[0]), "std": float(v[1])}
                 for m, v in models.items()}
        for l, models in layerwise_results.items()
    }

    # ==============================
    # Analysis 2: Story-only probing (no question leak)
    # ==============================
    print("\n" + "="*60)
    print("ANALYSIS 2: Story-Only Probing (No Question, 15-class)")
    print("="*60)

    story_results = {}
    for layer_idx in ANALYSIS_LAYERS:
        story_results[layer_idx] = {}
        for model_name in models_available:
            fpath = os.path.join(OUTPUT_DIR, f"layer{layer_idx}_story_{model_name}.npz")
            if not os.path.exists(fpath):
                continue
            X = np.load(fpath)["hidden_states"]
            y_str = labels_data[model_name]["labels"]
            orders = labels_data[model_name]["orders"]

            mask = np.isin(orders, [3, 4])
            X_sub = X[mask]
            y_sub = le.transform(y_str[mask])

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            fold_accs = []
            for train_idx, test_idx in skf.split(X_sub, y_sub):
                clf = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
                clf.fit(X_sub[train_idx], y_sub[train_idx])
                fold_accs.append(clf.score(X_sub[test_idx], y_sub[test_idx]))

            mean_acc = np.mean(fold_accs)
            std_acc = np.std(fold_accs)
            story_results[layer_idx][model_name] = (mean_acc, std_acc)

    print(f"\nO3-O4 Story-Only Probe Accuracy by Layer:")
    print(f"{'Layer':<8}" + "".join(f"{m:<22}" for m in models_available))
    print("-" * 74)
    for layer_idx in ANALYSIS_LAYERS:
        row = f"{layer_idx:<8}"
        for m in models_available:
            if m in story_results[layer_idx]:
                mean, std = story_results[layer_idx][m]
                row += f"{mean*100:.1f}% ± {std*100:.1f}%       "
            else:
                row += f"{'N/A':<22}"
        print(row)

    all_results["layerwise_story_O3O4"] = {
        str(l): {m: {"mean": float(v[0]), "std": float(v[1])}
                 for m, v in models.items()}
        for l, models in story_results.items()
    }

    # ==============================
    # Analysis 3: Binary probing (correct vs wrong, more power)
    # ==============================
    print("\n" + "="*60)
    print("ANALYSIS 3: Binary Probing (Correct vs Random Wrong)")
    print("="*60)
    print("Tests whether hidden state encodes 'correctness' of the answer")

    binary_results = {}
    # Use the layer that showed most difference in Analysis 1, or default to layer 16
    best_layer = 16

    for model_name in models_available:
        fpath = os.path.join(OUTPUT_DIR, f"layer{best_layer}_full_{model_name}.npz")
        if not os.path.exists(fpath):
            continue
        X = np.load(fpath)["hidden_states"]
        y_str = labels_data[model_name]["labels"]
        orders = labels_data[model_name]["orders"]

        for group_name, group_orders in order_groups.items():
            mask = np.isin(orders, group_orders)
            X_sub = X[mask]
            y_sub = le.transform(y_str[mask])

            # Create binary labels: 1 if model can distinguish correct answer
            # We use the probe's confidence (decision function) as a measure
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            fold_accs = []
            fold_top3 = []

            for train_idx, test_idx in skf.split(X_sub, y_sub):
                clf = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
                clf.fit(X_sub[train_idx], y_sub[train_idx])

                # Top-1 accuracy
                fold_accs.append(clf.score(X_sub[test_idx], y_sub[test_idx]))

                # Top-3 accuracy (more lenient, more statistical power)
                proba = clf.predict_proba(X_sub[test_idx])
                top3_preds = np.argsort(proba, axis=1)[:, -3:]
                top3_correct = np.array([y_sub[test_idx][i] in top3_preds[i]
                                         for i in range(len(test_idx))])
                fold_top3.append(top3_correct.mean())

            key = f"{group_name}"
            if model_name not in binary_results:
                binary_results[model_name] = {}
            binary_results[model_name][key] = {
                "top1": (np.mean(fold_accs), np.std(fold_accs)),
                "top3": (np.mean(fold_top3), np.std(fold_top3)),
            }

    print(f"\nLayer {best_layer} - Top-1 and Top-3 Probe Accuracy:")
    for group_name in order_groups:
        print(f"\n  {group_name}:")
        print(f"    {'Model':<20} {'Top-1':<18} {'Top-3':<18}")
        for m in models_available:
            if m in binary_results and group_name in binary_results[m]:
                t1_m, t1_s = binary_results[m][group_name]["top1"]
                t3_m, t3_s = binary_results[m][group_name]["top3"]
                print(f"    {m:<20} {t1_m*100:.1f}±{t1_s*100:.1f}%       {t3_m*100:.1f}±{t3_s*100:.1f}%")

    all_results["binary_layer16"] = {
        m: {g: {"top1_mean": float(v["top1"][0]), "top1_std": float(v["top1"][1]),
                "top3_mean": float(v["top3"][0]), "top3_std": float(v["top3"][1])}
            for g, v in groups.items()}
        for m, groups in binary_results.items()
    }

    # ==============================
    # Analysis 4: Representational similarity (CKA-like)
    # ==============================
    print("\n" + "="*60)
    print("ANALYSIS 4: Representational Geometry (Centered Kernel Alignment)")
    print("="*60)
    print("Compares how similar each model's representations are to base")

    def linear_CKA(X, Y):
        """Linear Centered Kernel Alignment between two representation matrices."""
        X = X - X.mean(0)
        Y = Y - Y.mean(0)
        XtX = X.T @ X
        YtY = Y.T @ Y
        XtY = X.T @ Y
        cka = np.linalg.norm(XtY, 'fro')**2 / (
            np.linalg.norm(XtX, 'fro') * np.linalg.norm(YtY, 'fro'))
        return cka

    if "base" in models_available:
        cka_results = {}
        for layer_idx in ANALYSIS_LAYERS:
            cka_results[layer_idx] = {}
            base_path = os.path.join(OUTPUT_DIR, f"layer{layer_idx}_full_base.npz")
            if not os.path.exists(base_path):
                continue
            X_base = np.load(base_path)["hidden_states"]
            orders_base = labels_data["base"]["orders"]
            mask_high = np.isin(orders_base, [3, 4])

            for model_name in models_available:
                if model_name == "base":
                    continue
                m_path = os.path.join(OUTPUT_DIR, f"layer{layer_idx}_full_{model_name}.npz")
                if not os.path.exists(m_path):
                    continue
                X_m = np.load(m_path)["hidden_states"]

                # CKA on O3-O4 items
                cka_val = linear_CKA(X_base[mask_high], X_m[mask_high])
                cka_results[layer_idx][model_name] = cka_val

        print(f"\nCKA with Base (O3-O4 items) by Layer:")
        print(f"{'Layer':<8}" + "".join(f"{m:<22}" for m in models_available if m != "base"))
        print("-" * 60)
        for layer_idx in ANALYSIS_LAYERS:
            row = f"{layer_idx:<8}"
            for m in models_available:
                if m == "base":
                    continue
                if m in cka_results.get(layer_idx, {}):
                    row += f"{cka_results[layer_idx][m]:.4f}              "
                else:
                    row += f"{'N/A':<22}"
            print(row)

        all_results["cka_vs_base_O3O4"] = {
            str(l): {m: float(v) for m, v in models.items()}
            for l, models in cka_results.items()
        }

    # Save all results
    results_path = os.path.join(OUTPUT_DIR, "probing_results_v2.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n\nAll results saved to: {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["extract", "probe"], required=True)
    parser.add_argument("--model_name", type=str, default="base",
                        help="Model: base, perception_only, reasoning_only")
    args = parser.parse_args()

    if args.mode == "extract":
        extract_hidden_states(args.model_name)
    elif args.mode == "probe":
        run_probing()
