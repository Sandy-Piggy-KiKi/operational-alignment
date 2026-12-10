# Operational Alignment in Process Supervision — Code and Technical Supplement

**Operational Alignment in Process Supervision:
Not All Reasoning Steps Transfer Equally for Theory of Mind**

Keyan Cheng, Wenjie Tang, Minne Li, Yuan Zhou — AAAI-27 (Main Technical Track)

This repository contains the code and the technical supplement for the paper.

| Path | Contents |
|---|---|
| `scripts/` | Data construction, QLoRA training, HI-TOM and OpenToM evaluation, linear probing, logit analysis, and the run scripts for each experiment |
| `data-samples/` | First 50 examples of every supervision condition and depth variant (format documentation) |
| `results/` | Evaluation outputs behind every table: HI-TOM and OpenToM, per condition and per seed |
| `probing_results_v3/` | Generation-level logit analysis reported in Section 4.6 |
| `supplement.pdf` | Technical supplement: hyperparameters, prompts, per-seed results, probing tables, statistics |

## Verifying the reported numbers

Run one command from the repository root:

```bash
python verify.py
```

It recomputes every value in Tables 2–5, the Qwen2.5-14B numbers in Section 4.5, and the
item-level discordant counts quoted in the text, printing PASS/FAIL against the paper. It
needs only the Python standard library — no models, no training data.

Every number in Tables 2–5 can be recomputed by hand from `results/`:

| Table | Files |
|---|---|
| Table 2 (HI-TOM) | `results/hitom_phase_<condition>{,_seed123,_seed456}_4bit.json`; `results/hitom_perception_freetext_seed*_4bit.json`; `results/hitom_7b_full_freetext_seed*_4bit.json`; base in `results/hitom_base_4bit.json` |
| Table 3 (OpenToM) | `results/opentom_<condition>_seed{123,456}.json` |
| Table 4 (depth) | `results/hitom_depth_n{1,2,3}_seed*_4bit.json` |
| Table 5 (Llama) | `results/llama/` |

Each JSON stores `per_order` counts (`correct`/`total`) and `accuracy_pct`, so means and standard
deviations recompute directly.

**OpenToM, seed 42.** The seed-42 OpenToM run is stored in `results/opentom_phase_results.json`
as an aggregate (keys `phase_perception_only`, `phase_full`, `phase_reasoning_only`), not as a
separate per-seed file. Table 3 is the mean over that run and the two per-seed files above; for
example, perception-only is (77.21 + 75.70 + 75.17)/3 = 76.0.

**What this repository does not let you check.** The supervised response-length statistics
quoted in Section 3.3 are computed over the full 1,147-example training corpus, which is not
redistributed here; only 50 examples per condition are included. Re-training from scratch
likewise requires that corpus and the base model weights, neither of which is released.

**Rounding.** Means are rounded half up to one decimal, which is what the paper reports. Note
that Python's built-in `round()` uses banker's rounding, so recomputing by hand can differ by
0.1 on exact ties (e.g. 41.25, 61.25).

---

## Code

### Requirements

- Python 3.10+, CUDA 12.1+, an NVIDIA GPU with ≥ 24 GB VRAM (experiments used a single RTX 4090)
- `pip install torch>=2.1.0 transformers>=4.40.0 peft>=0.10.0 bitsandbytes>=0.43.0 accelerate>=0.30.0 datasets scipy openai`

### Paths

Scripts use **relative defaults** and can be overridden by CLI flags or environment variables:

```bash
export MODEL_DIR=./models/Qwen2.5-7B-Instruct
export HITOM_FILE=./data/Hi-ToM_data.json
```

`eval_opentom_multiseed.py` talks to an OpenAI-compatible server; set `API_BASE_URL`
(default `http://localhost:6006/v1`).

### Scripts

| Script | Purpose |
|---|---|
| `make_phase_sft.py` | Build the five supervision conditions from game trajectories |
| `train_qlora.py` | QLoRA fine-tuning (all conditions) |
| `eval_hitom.py` | HI-TOM evaluation |
| `eval_opentom_multiseed.py` | OpenToM evaluation |
| `probing_analysis_v2.py` | Layer-wise linear probing (28 layers) |
| `probing_analysis_v3.py` | Generation-level logit analysis |
| `run_phase_exp.sh` | Train all conditions, seed 42 |
| `run_extra_seeds.sh` | Seeds 123 and 456 |
| `run_format_ablation.sh` | Perception rendered as prose vs. JSON |
| `run_curriculum.sh` | Two-stage curriculum (reported in the supplement) |
| `run_llama_hitom.sh` | Llama-3.1-8B cross-model replication |
| `run_eval_hitom.sh` | Batch evaluation wrapper |
| `setup_depth_exp.sh` | Depth-axis experiment setup |
| `diagnose_format.py` | Response-format diagnosis |

### Hyperparameters

QLoRA rank 64, alpha 128, dropout 0.05, 3 epochs, learning rate 2e-4 with cosine schedule,
effective batch size 8, max sequence length 4,096, 4-bit NF4. Identical across all
conditions; only the supervised assistant content differs.

### Benchmarks

- **HI-TOM** — <https://github.com/ying-hui-he/Hi-ToM_dataset> (1,200 questions, orders 0–4)
- **OpenToM** — <https://github.com/SeacowX/OpenToM>

---

## Data samples

`data-samples/` contains the first 50 examples of every supervision condition and of the
depth variants, provided to document the exact data format and the construction described in
Section 1 of the supplement. These are samples only; the full training corpora are not
redistributed here.

## Technical supplement

`supplement.pdf` contains:

1. Training data construction and examples for all supervision conditions
2. Complete hyperparameter specifications
3. Evaluation prompt templates
4. Per-seed results for every experiment reported in the paper
5. The layer-wise probing analysis
6. The response-format diagnosis
7. Qualitative error analysis
8. Statistical analysis details, including the item-level paired tests

## Citation

```bibtex
@inproceedings{cheng2027operational,
  title     = {Operational Alignment in Process Supervision: Not All Reasoning Steps Transfer Equally for Theory of Mind},
  author    = {Cheng, Keyan and Tang, Wenjie and Li, Minne and Zhou, Yuan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Code is provided for research use. Data samples are released for research use only.
