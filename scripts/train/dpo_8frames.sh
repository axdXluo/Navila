#!/bin/bash
#
# Direct Preference Optimization (DPO) Training Script for NaVILA Model
#
# DPO is a simpler alternative to PPO that directly optimizes the policy
# using preference data (successful vs failed trajectories) without requiring
# a separate reward model or value function.
#
# Usage:
#   bash scripts/train/dpo_8frames.sh
#
# Data Format:
#   DPO requires preference pairs: each sample should have:
#   - prompt: navigation instruction
#   - chosen: successful trajectory response
#   - rejected: failed trajectory response
#   - image/video: visual observations
#

OUTPUT="./checkpoints/navila-8b-8f-dpo"

# Create output directory
mkdir -p $OUTPUT

# DPO Training Configuration
torchrun --nnodes=${n_node:-1} --nproc_per_node=${GPUS_PER_NODE:-8} --master_port=${MASTER_PORT:-29500} \
    --master_addr ${MASTER_ADDR:-127.0.0.1} --node_rank=${CURRENT_RANK:-0} \
    llava/train/train_dpo.py \
    --longvila_sampler True \
    --deepspeed ./scripts/zero3.json \
    --model_name_or_path a8cheng/navila-llama3-8b-8f \
    --version llama_3 \
    --seed 42 \
    --data_mixture r2r+rxr+envdrop \
    --vision_tower google/siglip-so400m-patch14-384 \
    --mm_vision_select_feature cls_patch \
    --mm_projector mlp_downsample \
    --num_video_frames 8 \
    --tune_vision_tower True \
    --tune_mm_projector True \
    --tune_language_model True \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio resize \
    --bf16 True \
    --output_dir $OUTPUT \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --do_eval False \
    --save_strategy "steps" \
    --save_steps 100 \
    --fps 0.0 \
    --save_total_limit 2 \
    --learning_rate 5e-7 \
    --weight_decay 0. \
    --warmup_ratio 0.1 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --dataloader_num_workers 8 \
    --lazy_preprocess True \
    --report_to wandb \
    --beta 0.1 \
    --label_smoothing 0.0 \
    --loss_type "sigmoid" \
    --dpo_use_preference_data True

echo "DPO training completed! Checkpoint saved to: $OUTPUT"
