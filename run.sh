#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ---- Full model: day/week buckets enabled (default) ----
python3 -u "${SCRIPT_DIR}/train.py" \
    --training_mode no_valid_tail \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_epochs 7 \
    --save_epoch_start 3 \
    --save_epoch_end 7 \
    --late_train_hours 1.0 \
    --late_train_start_epoch 1 \
    --seq_encoder_type swiglu \
    --num_workers 8 \
    "$@"

# ---- Ablation: disable day-of-month buckets ----
# python3 -u "${SCRIPT_DIR}/train.py" \
#     --training_mode no_valid_tail \
#     --ns_tokenizer_type rankmixer \
#     --user_ns_tokens 5 \
#     --item_ns_tokens 2 \
#     --num_queries 2 \
#     --ns_groups_json "" \
#     --emb_skip_threshold 1000000 \
#     --num_epochs 7 \
#     --save_epoch_start 3 \
#     --save_epoch_end 7 \
#     --late_train_hours 1.0 \
#     --late_train_start_epoch 1 \
#     --seq_encoder_type swiglu \
#     --num_workers 8 \
#     --no_day_buckets \
#     "$@"

# ---- Ablation: disable day-of-week buckets ----
# python3 -u "${SCRIPT_DIR}/train.py" \
#     --training_mode no_valid_tail \
#     --ns_tokenizer_type rankmixer \
#     --user_ns_tokens 5 \
#     --item_ns_tokens 2 \
#     --num_queries 2 \
#     --ns_groups_json "" \
#     --emb_skip_threshold 1000000 \
#     --num_epochs 7 \
#     --save_epoch_start 3 \
#     --save_epoch_end 7 \
#     --late_train_hours 1.0 \
#     --late_train_start_epoch 1 \
#     --seq_encoder_type swiglu \
#     --num_workers 8 \
#     --no_week_buckets \
#     "$@"

# ---- Ablation: disable both day/week buckets ----
# python3 -u "${SCRIPT_DIR}/train.py" \
#     --training_mode no_valid_tail \
#     --ns_tokenizer_type rankmixer \
#     --user_ns_tokens 5 \
#     --item_ns_tokens 2 \
#     --num_queries 2 \
#     --ns_groups_json "" \
#     --emb_skip_threshold 1000000 \
#     --num_epochs 7 \
#     --save_epoch_start 3 \
#     --save_epoch_end 7 \
#     --late_train_hours 1.0 \
#     --late_train_start_epoch 1 \
#     --seq_encoder_type swiglu \
#     --num_workers 8 \
#     --no_day_buckets \
#     --no_week_buckets \
#     "$@"

# ---- Optional inference example ----
# export MODEL_OUTPUT_PATH="/path/to/ckpt"
# export EVAL_DATA_PATH="/path/to/test_data"
# export EVAL_RESULT_PATH="/path/to/output"
# python3 -u "${SCRIPT_DIR}/infer.py"
