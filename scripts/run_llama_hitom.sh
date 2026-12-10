#!/bin/bash
# Cross-model validation: Train and evaluate on Llama-3.1-8B-Instruct
# Tests whether operational alignment holds with a different base model

MODEL_DIR="/path/to/Meta-Llama-3.1-8B-Instruct"
HITOM_FILE="/path/to/Hi-ToM_data.json"
OUTPUT_DIR="results/llama"

mkdir -p $OUTPUT_DIR

# Base evaluation
python scripts/eval_hitom.py \
    --model_path $MODEL_DIR \
    --hitom_file $HITOM_FILE \
    --output $OUTPUT_DIR/hitom_llama_base_4bit.json \
    --use_4bit

# Perception-only (3 seeds)
for SEED in 42 123 456; do
    python scripts/train_qlora.py \
        --model_name $MODEL_DIR \
        --data_file data/perception_only_train.jsonl \
        --dev_file data/perception_only_dev.jsonl \
        --output_dir checkpoints/llama_perception_only_seed${SEED} \
        --seed $SEED \
        --use_4bit

    python scripts/eval_hitom.py \
        --model_path $MODEL_DIR \
        --adapter_path checkpoints/llama_perception_only_seed${SEED} \
        --hitom_file $HITOM_FILE \
        --output $OUTPUT_DIR/hitom_llama_perception_only_seed${SEED}_4bit.json \
        --use_4bit
done

# Reasoning-only (3 seeds)
for SEED in 42 123 456; do
    python scripts/train_qlora.py \
        --model_name $MODEL_DIR \
        --data_file data/reasoning_only_train.jsonl \
        --dev_file data/reasoning_only_dev.jsonl \
        --output_dir checkpoints/llama_reasoning_only_seed${SEED} \
        --seed $SEED \
        --use_4bit

    python scripts/eval_hitom.py \
        --model_path $MODEL_DIR \
        --adapter_path checkpoints/llama_reasoning_only_seed${SEED} \
        --hitom_file $HITOM_FILE \
        --output $OUTPUT_DIR/hitom_llama_reasoning_only_seed${SEED}_4bit.json \
        --use_4bit
done

echo "Llama cross-model validation complete."
