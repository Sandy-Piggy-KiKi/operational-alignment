#!/bin/bash
# Point 2 - Evaluate all 5 LoRA conditions on HI-TOM
# Run AFTER training completes. Total time ~2.5 hours.

set -e

PROJ_DIR="."
MODEL_PATH="./models/Qwen2.5-7B-Instruct"
EVAL_SCRIPT="${PROJ_DIR}/scripts/eval_hitom.py"
CKPT_DIR="${PROJ_DIR}/checkpoints"
RESULT_DIR="${PROJ_DIR}/results"
HITOM_FILE="./data/Hi-ToM_data.json"

CONDITIONS=(full decision_only perception_only no_reasoning reasoning_only)

mkdir -p "$RESULT_DIR"

# 1. Evaluate base model (no LoRA)
echo "============================================"
echo "Evaluating: base (no adapter)"
echo "============================================"
python "$EVAL_SCRIPT" \
    --model_path "$MODEL_PATH" \
    --hitom_file "$HITOM_FILE" \
    --output "${RESULT_DIR}/hitom_base.json"

# 2. Evaluate each LoRA condition
for COND in "${CONDITIONS[@]}"; do
    echo "============================================"
    echo "Evaluating: lora_${COND}"
    echo "============================================"
    python "$EVAL_SCRIPT" \
        --model_path "$MODEL_PATH" \
        --adapter_path "${CKPT_DIR}/lora_${COND}" \
        --hitom_file "$HITOM_FILE" \
        --output "${RESULT_DIR}/hitom_lora_${COND}.json"
done

echo "============================================"
echo "All evaluations complete! Results in: ${RESULT_DIR}"
echo "============================================"
