#!/bin/bash
# Point 2 - Phase-Level Supervision Comparison: 5 QLoRA training runs
# Run on single 4090 GPU. Total time ~7-8 hours.

set -e

PROJ_DIR="."
MODEL_PATH="./models/Qwen2.5-7B-Instruct"
TRAIN_SCRIPT="${PROJ_DIR}/scripts/train_qlora.py"
DATA_DIR="${PROJ_DIR}/data"
CKPT_DIR="${PROJ_DIR}/checkpoints"

CONDITIONS=(full decision_only perception_only no_reasoning reasoning_only)

for COND in "${CONDITIONS[@]}"; do
    echo "============================================"
    echo "Training condition: ${COND}"
    echo "Start time: $(date)"
    echo "============================================"

    python "$TRAIN_SCRIPT" \
        --model_name_or_path "$MODEL_PATH" \
        --train_file "${DATA_DIR}/${COND}_train.jsonl" \
        --dev_file "${DATA_DIR}/${COND}_dev.jsonl" \
        --output_dir "${CKPT_DIR}/lora_${COND}" \
        --num_train_epochs 3 \
        --learning_rate 2e-4 \
        --lora_r 64 \
        --lora_alpha 128 \
        --lora_dropout 0.05 \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 8 \
        --warmup_ratio 0.03 \
        --lr_scheduler_type cosine \
        --seq_len 4096 \
        --bf16 \
        --gradient_checkpointing \
        --trust_remote_code \
        --seed 42 \
        --logging_steps 10 \
        --save_steps 9999 \
        --load_best_model_at_end \
        --eval_steps 50 \
        --report_file "${CKPT_DIR}/lora_${COND}/train_report.json"

    echo "Finished condition: ${COND} at $(date)"
    echo ""
done

echo "============================================"
echo "All 5 conditions complete!"
echo "============================================"
