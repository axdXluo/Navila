#!/bin/bash
#
# Reinforcement Learning (PPO) Training Script for NaVILA Model
#
# This script performs PPO-based reinforcement learning post-training
# on the NaVILA model for improved navigation performance.
#
# Usage:
#   bash scripts/train/rl_ppo_8frames.sh
#
# Requirements:
#   - Pretrained NaVILA model (SFT checkpoint)
#   - Navigation dataset with reward signals
#   - Sufficient GPU memory for PPO training
#

OUTPUT="./checkpoints/navila-8b-8f-rl-ppo"

# Create output directory
mkdir -p $OUTPUT

# PPO Training Configuration
torchrun --nnodes=${n_node:-1} --nproc_per_node=${GPUS_PER_NODE:-8} --master_port=${MASTER_PORT:-29500} \
    --master_addr ${MASTER_ADDR:-127.0.0.1} --node_rank=${CURRENT_RANK:-0} \
    llava/train/train_rl.py \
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
    --save_steps 200 \
    --fps 0.0 \
    --save_total_limit 2 \
    --learning_rate 5e-6 \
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
    --use_ppo True \
    --ppo_epochs 4 \
    --init_kl_coef 0.2 \
    --target_kl 6.0 \
    --gamma 1.0 \
    --lam 0.95 \
    --cliprange 0.2 \
    --cliprange_value 0.2 \
    --vf_coef 0.1 \
    --use_success_reward True \
    --use_distance_reward True \
    --distance_reward_weight 0.3 \
    --success_reward_value 1.0 \
    --failure_reward_value -0.5

echo "RL training completed! Checkpoint saved to: $OUTPUT"
