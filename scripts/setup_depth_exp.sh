#!/bin/bash
# Point 2 - Depth Axis Experiment + Linchpin 4-bit Validation
# ============================================================
# AutoDL 4090 一键脚本 (第二批实验)
#
# 包含三部分：
#   Part A: Linchpin 测试 — 用 4-bit 重测 phase supervision adapters + base (验证论文结论)
#   Part B: 深度轴主实验 — N=1/N=2/N=3 全字段训练 (各 3 个 seed)
#   Part C: HI-TOM 评测 — 所有新adapter + base 在 4-bit 下评测
#
# 使用方法：
#   1. Clone this repository onto the GPU machine
#   2. 上传 Hi-ToM_data.json 到 ./data/Hi-ToM_data.json
#   3. ssh 登录后执行：
#      cd .
#      bash scripts/setup_depth_exp.sh
#
# 预计时间：
#   Part A (phase重训 5条件): ~7h
#   Part B (depth 3×3 seeds): ~14h
#   Part C (HI-TOM评测 全部): ~6h
#   总计: ~27h (建议 tmux 挂着跑)

set -e

PROJ_DIR="."
MODEL_DIR="./models/Qwen2.5-7B-Instruct"
HITOM_FILE="./data/Hi-ToM_data.json"

TRAIN_SCRIPT="${PROJ_DIR}/scripts/train_qlora.py"
EVAL_SCRIPT="${PROJ_DIR}/scripts/eval_hitom.py"
DATA_DIR="${PROJ_DIR}/data"
CKPT_DIR="${PROJ_DIR}/checkpoints"
RESULTS_DIR="${PROJ_DIR}/results"

mkdir -p "$CKPT_DIR" "$RESULTS_DIR"

# ============================================================
# Step 0: Install dependencies + download model
# ============================================================
echo "============================================"
echo "Step 0: Environment setup"
echo "============================================"

PIP_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"

echo "Using pip mirror: $PIP_MIRROR"
pip install --upgrade pip -i "$PIP_MIRROR"
pip install -i "$PIP_MIRROR" --progress-bar on \
    "transformers>=4.40.0" \
    "peft>=0.10.0" \
    "bitsandbytes>=0.43.0" \
    "accelerate>=0.30.0" \
    "datasets" \
    "scipy" \
    "modelscope"
echo "All dependencies installed."

if [ -d "$MODEL_DIR" ] && [ -f "$MODEL_DIR/config.json" ]; then
    echo "Model already exists at $MODEL_DIR, skipping download."
else
    echo "Downloading Qwen2.5-7B-Instruct from ModelScope (~15GB, may take 10-20 min)..."
    python -c "
import os
os.environ['MODELSCOPE_CACHE'] = './modelscope_cache'
from modelscope import snapshot_download
snapshot_download('Qwen/Qwen2.5-7B-Instruct', local_dir='$MODEL_DIR')
print('Download complete!')
"
    echo "Model downloaded to $MODEL_DIR"
fi

# ============================================================
# Common training function
# ============================================================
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

# ============================================================
# Part A: Re-train phase supervision (5 conditions, seed=42)
# This reproduces the lost adapters from first batch
# ============================================================
echo ""
echo "============================================"
echo "Part A: Phase supervision re-training (5 conditions)"
echo "============================================"

PHASE_CONDITIONS=(full decision_only perception_only no_reasoning reasoning_only)

for COND in "${PHASE_CONDITIONS[@]}"; do
    train_one \
        "${DATA_DIR}/${COND}_train.jsonl" \
        "${DATA_DIR}/${COND}_dev.jsonl" \
        "${CKPT_DIR}/phase_lora_${COND}" \
        42
done

echo "Part A complete!"

# ============================================================
# Part B: Depth axis main experiment (N=1, N=2, N=3 × 3 seeds)
# Full trajectory (all fields), varying only recursion depth N
# ============================================================
echo ""
echo "============================================"
echo "Part B: Depth axis experiment (3 depths × 3 seeds)"
echo "============================================"

DEPTHS=(n1 n2 n3)
SEEDS=(42 123 456)

for DEPTH in "${DEPTHS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        train_one \
            "${DATA_DIR}/depth_${DEPTH}_train.jsonl" \
            "${DATA_DIR}/depth_${DEPTH}_dev.jsonl" \
            "${CKPT_DIR}/depth_lora_${DEPTH}_seed${SEED}" \
            "$SEED"
    done
done

echo "Part B complete!"

# ============================================================
# Part C: HI-TOM Evaluation (ALL adapters + base, in 4-bit)
# ============================================================
echo ""
echo "============================================"
echo "Part C: HI-TOM evaluation (4-bit mode)"
echo "============================================"

eval_one() {
    local ADAPTER_PATH="$1"
    local OUTPUT_FILE="$2"
    local LABEL="$3"

    echo "[EVAL] ${LABEL} started at $(date)"

    if [ "$ADAPTER_PATH" = "none" ]; then
        python "$EVAL_SCRIPT" \
            --model_path "$MODEL_DIR" \
            --hitom_file "$HITOM_FILE" \
            --output "$OUTPUT_FILE" \
            --use_4bit
    else
        python "$EVAL_SCRIPT" \
            --model_path "$MODEL_DIR" \
            --adapter_path "$ADAPTER_PATH" \
            --hitom_file "$HITOM_FILE" \
            --output "$OUTPUT_FILE" \
            --use_4bit
    fi

    echo "[EVAL] ${LABEL} done at $(date)"
}

# Base model (no adapter)
eval_one "none" "${RESULTS_DIR}/hitom_base_4bit.json" "base (4-bit)"

# Phase supervision conditions
for COND in "${PHASE_CONDITIONS[@]}"; do
    eval_one \
        "${CKPT_DIR}/phase_lora_${COND}" \
        "${RESULTS_DIR}/hitom_phase_${COND}_4bit.json" \
        "phase:${COND} (4-bit)"
done

# Depth axis (all 9 adapters)
for DEPTH in "${DEPTHS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        eval_one \
            "${CKPT_DIR}/depth_lora_${DEPTH}_seed${SEED}" \
            "${RESULTS_DIR}/hitom_depth_${DEPTH}_seed${SEED}_4bit.json" \
            "depth:${DEPTH}/seed${SEED} (4-bit)"
    done
done

echo ""
echo "============================================"
echo "ALL DONE!"
echo "============================================"
echo ""
echo "Results summary:"
echo "  Phase adapters: ${CKPT_DIR}/phase_lora_*"
echo "  Depth adapters: ${CKPT_DIR}/depth_lora_*"
echo "  HI-TOM results: ${RESULTS_DIR}/hitom_*_4bit.json"
echo ""
echo "Download everything:"
echo "  scp -r root@<ip>:${PROJ_DIR}/checkpoints ."
echo "  scp -r root@<ip>:${PROJ_DIR}/results ."
echo "============================================"
