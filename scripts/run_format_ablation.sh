#!/bin/bash
# Format ablation: Perception-only (text format) vs Perception-only (JSON)
# Tests whether cognitive operation or output format drives transfer

MODEL_DIR="/path/to/Qwen2.5-7B-Instruct"
HITOM_FILE="/path/to/Hi-ToM_data.json"

# Train perception_freetext with 3 seeds
for SEED in 42 123 456; do
    python scripts/train_qlora.py \
        --model_name $MODEL_DIR \
        --data_file data/perception_freetext_train.jsonl \
        --output_dir checkpoints/perception_freetext_seed${SEED} \
        --seed $SEED \
        --use_4bit

    python scripts/eval_hitom.py \
        --model_path $MODEL_DIR \
        --adapter_path checkpoints/perception_freetext_seed${SEED} \
        --hitom_file $HITOM_FILE \
        --output results/hitom_perception_freetext_seed${SEED}_4bit.json \
        --use_4bit
done

echo "Format ablation complete."
