#!/bin/bash
# Point 2 - 补 seed 实验
# 训练 perception_only, reasoning_only, no_reasoning 各 2 个额外 seed
# 然后在 4-bit 下评测 HI-TOM
#
# 使用方法：
#   1. 先关掉 vLLM 服务 (如果在跑的话)
#   2. cd .
#   3. bash scripts/run_extra_seeds.sh

set -e

PROJ_DIR="."
MODEL_DIR="./models/Qwen2.5-7B-Instruct"
HITOM_FILE="./data/Hi-ToM_data.json"

TRAIN_SCRIPT="${PROJ_DIR}/scripts/train_qlora.py"
EVAL_SCRIPT="${PROJ_DIR}/scripts/eval_hitom.py"
DATA_DIR="${PROJ_DIR}/data"
CKPT_DIR="${PROJ_DIR}/checkpoints"
RESULTS_DIR="${PROJ_DIR}/results"

PIP_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"

# Ensure deps
pip install -i "$PIP_MIRROR" --progress-bar on \
    "transformers>=4.40.0" "peft>=0.10.0" "bitsandbytes>=0.43.0" \
    "accelerate>=0.30.0" "datasets" "scipy" 2>/dev/null

mkdir -p "$CKPT_DIR" "$RESULTS_DIR"

# Training function
train_one() {
    local TRAIN_FILE="$1"
    local DEV_FILE="$2"
    local OUTPUT_DIR="$3"
    local SEED="$4"

    echo "[TRAIN] $OUTPUT_DIR (seed=$SEED) started at $(date)"
    python "$TRAIN_SCRIPT" \
        --model_name_or_path "$MODEL_DIR" \
        --train_file "$TRAIN_FILE" \
        --dev_file "$DEV_FILE" \
        --output_dir "$OUTPUT_DIR" \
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
        --seed "$SEED" \
        --logging_steps 10 \
        --save_steps 10000 \
        --load_best_model_at_end \
        --eval_steps 50 \
        --report_file "${OUTPUT_DIR}/train_report.json"
    echo "[TRAIN] $OUTPUT_DIR done at $(date)"
}

# Eval function
eval_one() {
    local ADAPTER_PATH="$1"
    local OUTPUT_FILE="$2"
    local LABEL="$3"

    echo "[EVAL] ${LABEL} started at $(date)"
    python "$EVAL_SCRIPT" \
        --model_path "$MODEL_DIR" \
        --adapter_path "$ADAPTER_PATH" \
        --hitom_file "$HITOM_FILE" \
        --output "$OUTPUT_FILE" \
        --use_4bit
    echo "[EVAL] ${LABEL} done at $(date)"
}

# ============================================================
echo "============================================"
echo "Part 1: Training 6 adapters (3 conditions × 2 seeds)"
echo "============================================"

CONDITIONS=(perception_only reasoning_only no_reasoning)
SEEDS=(123 456)

for COND in "${CONDITIONS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        train_one \
            "${DATA_DIR}/${COND}_train.jsonl" \
            "${DATA_DIR}/${COND}_dev.jsonl" \
            "${CKPT_DIR}/phase_lora_${COND}_seed${SEED}" \
            "$SEED"
    done
done

echo "Part 1 complete!"

# ============================================================
echo ""
echo "============================================"
echo "Part 2: HI-TOM evaluation (6 new adapters, 4-bit)"
echo "============================================"

for COND in "${CONDITIONS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        eval_one \
            "${CKPT_DIR}/phase_lora_${COND}_seed${SEED}" \
            "${RESULTS_DIR}/hitom_phase_${COND}_seed${SEED}_4bit.json" \
            "phase:${COND}/seed${SEED}"
    done
done

echo ""
echo "============================================"
echo "ALL DONE!"
echo "New results in: ${RESULTS_DIR}/hitom_phase_*_seed*_4bit.json"
echo "============================================"
