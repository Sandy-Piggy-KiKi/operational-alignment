#!/bin/bash
# Point 2 - Curriculum Training Experiment
# Stage 1: Train on perception_only (1 epoch) — build belief representation foundation
# Stage 2: Continue training on no_reasoning (2 epochs) — learn full decision chain without reasoning interference
#
# Compare against: direct no_reasoning (3 epochs) which we already have
#
# Usage:
#   1. Kill vLLM first: pkill -f vllm
#   2. cd .
#   3. bash scripts/run_curriculum.sh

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

pip install -i "$PIP_MIRROR" --progress-bar on \
    "transformers>=4.40.0" "peft>=0.10.0" "bitsandbytes>=0.43.0" \
    "accelerate>=0.30.0" "datasets" "scipy" 2>/dev/null

mkdir -p "$CKPT_DIR" "$RESULTS_DIR"

echo "============================================"
echo "Curriculum Experiment: perception(1ep) -> no_reasoning(2ep)"
echo "============================================"

# Stage 1: Train perception_only for 1 epoch
echo ""
echo "[Stage 1] Training perception_only for 1 epoch (seed=42)"
echo "Start: $(date)"

python "$TRAIN_SCRIPT" \
    --model_name_or_path "$MODEL_DIR" \
    --train_file "${DATA_DIR}/perception_only_train.jsonl" \
    --dev_file "${DATA_DIR}/perception_only_dev.jsonl" \
    --output_dir "${CKPT_DIR}/curriculum_stage1_perception" \
    --num_train_epochs 1 \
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
    --save_steps 10000 \
    --eval_steps 50 \
    --report_file "${CKPT_DIR}/curriculum_stage1_perception/train_report.json"

echo "[Stage 1] Done: $(date)"

# Stage 2: Continue training on no_reasoning for 2 epochs, starting from Stage 1 adapter
echo ""
echo "[Stage 2] Training no_reasoning for 2 epochs on top of Stage 1 adapter (seed=42)"
echo "Start: $(date)"

python "$TRAIN_SCRIPT" \
    --model_name_or_path "$MODEL_DIR" \
    --adapter_path "${CKPT_DIR}/curriculum_stage1_perception" \
    --train_file "${DATA_DIR}/no_reasoning_train.jsonl" \
    --dev_file "${DATA_DIR}/no_reasoning_dev.jsonl" \
    --output_dir "${CKPT_DIR}/curriculum_full" \
    --num_train_epochs 2 \
    --learning_rate 1e-4 \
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
    --save_steps 10000 \
    --eval_steps 50 \
    --report_file "${CKPT_DIR}/curriculum_full/train_report.json"

echo "[Stage 2] Done: $(date)"

# Also run with 2 more seeds for error bars
for SEED in 123 456; do
    echo ""
    echo "[Curriculum seed=${SEED}] Stage 1: perception_only 1 epoch"
    python "$TRAIN_SCRIPT" \
        --model_name_or_path "$MODEL_DIR" \
        --train_file "${DATA_DIR}/perception_only_train.jsonl" \
        --dev_file "${DATA_DIR}/perception_only_dev.jsonl" \
        --output_dir "${CKPT_DIR}/curriculum_stage1_perception_seed${SEED}" \
        --num_train_epochs 1 \
        --learning_rate 2e-4 \
        --lora_r 64 --lora_alpha 128 --lora_dropout 0.05 \
        --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
        --warmup_ratio 0.03 --lr_scheduler_type cosine \
        --seq_len 4096 --bf16 --gradient_checkpointing --trust_remote_code \
        --seed "$SEED" --logging_steps 10 --save_steps 10000 --eval_steps 50 \
        --report_file "${CKPT_DIR}/curriculum_stage1_perception_seed${SEED}/train_report.json"

    echo "[Curriculum seed=${SEED}] Stage 2: no_reasoning 2 epochs"
    python "$TRAIN_SCRIPT" \
        --model_name_or_path "$MODEL_DIR" \
        --adapter_path "${CKPT_DIR}/curriculum_stage1_perception_seed${SEED}" \
        --train_file "${DATA_DIR}/no_reasoning_train.jsonl" \
        --dev_file "${DATA_DIR}/no_reasoning_dev.jsonl" \
        --output_dir "${CKPT_DIR}/curriculum_full_seed${SEED}" \
        --num_train_epochs 2 \
        --learning_rate 1e-4 \
        --lora_r 64 --lora_alpha 128 --lora_dropout 0.05 \
        --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
        --warmup_ratio 0.03 --lr_scheduler_type cosine \
        --seq_len 4096 --bf16 --gradient_checkpointing --trust_remote_code \
        --seed "$SEED" --logging_steps 10 --save_steps 10000 --eval_steps 50 \
        --report_file "${CKPT_DIR}/curriculum_full_seed${SEED}/train_report.json"
done

echo ""
echo "============================================"
echo "All curriculum training done. Now evaluating on HI-TOM."
echo "============================================"

# Evaluate all 3 curriculum adapters
for SEED in 42 123 456; do
    ADAPTER="${CKPT_DIR}/curriculum_full"
    OUTPUT="${RESULTS_DIR}/hitom_curriculum_seed${SEED}_4bit.json"
    if [ "$SEED" != "42" ]; then
        ADAPTER="${CKPT_DIR}/curriculum_full_seed${SEED}"
    fi
    echo "[EVAL] curriculum seed=${SEED}"
    python "$EVAL_SCRIPT" \
        --model_path "$MODEL_DIR" \
        --adapter_path "$ADAPTER" \
        --hitom_file "$HITOM_FILE" \
        --output "$OUTPUT" \
        --use_4bit
done

echo ""
echo "============================================"
echo "ALL DONE!"
echo "Results: ${RESULTS_DIR}/hitom_curriculum_*_4bit.json"
echo "============================================"
