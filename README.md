# Technical Supplement

**Operational Alignment in Process Supervision:
Not All Reasoning Steps Transfer Equally for Theory of Mind**

Keyan Cheng, Wenjie Tang, Minne Li, Yuan Zhou — AAAI-27 (Main Technical Track)

`supplement.pdf` is the technical supplement to the paper. It contains:

1. Training data construction and examples for all supervision conditions
2. Complete hyperparameter specifications
3. Evaluation prompt templates
4. Per-seed results for every experiment reported in the paper
5. The layer-wise probing analysis
6. The response-format diagnosis
7. Qualitative error analysis
8. Statistical analysis details, including the item-level paired tests

## Data samples

`data-samples/` contains the first 50 examples of every supervision condition and of the
depth variants, provided to document the exact data format and the construction described in
Section 1 of the supplement. These are samples only; the full training corpora are not
redistributed here.

## Citation

```bibtex
@inproceedings{cheng2027operational,
  title     = {Operational Alignment in Process Supervision: Not All Reasoning Steps Transfer Equally for Theory of Mind},
  author    = {Cheng, Keyan and Tang, Wenjie and Li, Minne and Zhou, Yuan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
