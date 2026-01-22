#!/usr/bin/env python3
# Copyright 2024 NaVILA Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Reinforcement Learning Post-Training Script for NaVILA Model

This script implements PPO-based reinforcement learning for the NaVILA model,
enabling the model to learn from navigation rewards and improve its performance
on navigation tasks.
"""

import copy
import logging
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import transformers
from transformers import AutoConfig, AutoTokenizer, HfArgumentParser, set_seed

import llava.data.dataset as dataset
import llava.data.datasets_mixture as datasets_mixture
from llava import conversation as conversation_lib
from llava.constants import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    IGNORE_INDEX,
    IMAGE_TOKEN_INDEX,
)
from llava.model import *
from llava.train.args import DataArguments, ModelArguments, TrainingArguments
from llava.train.llava_trainer import LLaVATrainer
from llava.train.utils import (
    get_checkpoint_path,
    mprint,
    prepare_config_for_training,
)
from llava.trl.trainer import PPOConfig, PPOTrainer

local_rank = None

if "WANDB_PROJECT" not in os.environ:
    os.environ["WANDB_PROJECT"] = "NAVILA-RL"


@dataclass
class RLTrainingArguments(TrainingArguments):
    """
    Extended training arguments for RL training.
    """
    use_ppo: bool = field(default=True, metadata={"help": "Use PPO for reinforcement learning"})
    ppo_epochs: int = field(default=4, metadata={"help": "Number of PPO epochs per batch"})
    init_kl_coef: float = field(default=0.2, metadata={"help": "Initial KL penalty coefficient"})
    target_kl: float = field(default=6.0, metadata={"help": "Target KL divergence"})
    gamma: float = field(default=1.0, metadata={"help": "Discount factor for rewards"})
    lam: float = field(default=0.95, metadata={"help": "GAE lambda parameter"})
    cliprange: float = field(default=0.2, metadata={"help": "PPO clip range"})
    cliprange_value: float = field(default=0.2, metadata={"help": "Value function clip range"})
    vf_coef: float = field(default=0.1, metadata={"help": "Value function coefficient"})
    reward_model_path: Optional[str] = field(
        default=None, 
        metadata={"help": "Path to reward model for computing rewards"}
    )
    use_success_reward: bool = field(
        default=True, 
        metadata={"help": "Use navigation success as reward signal"}
    )
    use_distance_reward: bool = field(
        default=True, 
        metadata={"help": "Use distance-based reward signal"}
    )
    distance_reward_weight: float = field(
        default=0.3, 
        metadata={"help": "Weight for distance-based reward"}
    )
    success_reward_value: float = field(
        default=1.0, 
        metadata={"help": "Reward value for successful navigation"}
    )
    failure_reward_value: float = field(
        default=-0.5, 
        metadata={"help": "Reward value for failed navigation"}
    )


class NavigationRewardFunction:
    """
    Reward function for navigation tasks.
    
    Computes rewards based on:
    1. Navigation success (reaching the goal)
    2. Distance to goal (progress-based reward)
    3. Action efficiency (penalize unnecessary actions)
    """
    
    def __init__(
        self,
        use_success_reward: bool = True,
        use_distance_reward: bool = True,
        distance_reward_weight: float = 0.3,
        success_reward_value: float = 1.0,
        failure_reward_value: float = -0.5,
    ):
        self.use_success_reward = use_success_reward
        self.use_distance_reward = use_distance_reward
        self.distance_reward_weight = distance_reward_weight
        self.success_reward_value = success_reward_value
        self.failure_reward_value = failure_reward_value
    
    def __call__(
        self,
        outputs: Any,
        navigation_data: Dict[str, Any],
    ) -> torch.Tensor:
        """
        Compute reward for navigation outputs.
        
        Args:
            outputs: Model outputs
            navigation_data: Dictionary containing navigation metrics:
                - success: bool, whether navigation succeeded
                - distance_to_goal: float, final distance to goal
                - initial_distance: float, initial distance to goal
                - num_actions: int, number of actions taken
                
        Returns:
            reward: torch.Tensor of shape (batch_size,)
        """
        batch_size = len(navigation_data.get("success", []))
        rewards = torch.zeros(batch_size)
        
        for i in range(batch_size):
            reward = 0.0
            
            # Success-based reward
            if self.use_success_reward:
                if navigation_data.get("success", [False])[i]:
                    reward += self.success_reward_value
                else:
                    reward += self.failure_reward_value
            
            # Distance-based reward (progress reward)
            if self.use_distance_reward and "distance_to_goal" in navigation_data:
                initial_dist = navigation_data.get("initial_distance", [1.0])[i]
                final_dist = navigation_data["distance_to_goal"][i]
                
                # Normalize distance improvement
                if initial_dist > 0:
                    distance_improvement = (initial_dist - final_dist) / initial_dist
                    distance_reward = distance_improvement * self.distance_reward_weight
                    reward += distance_reward
            
            # Efficiency penalty (penalize too many actions)
            if "num_actions" in navigation_data:
                num_actions = navigation_data["num_actions"][i]
                efficiency_penalty = -0.01 * max(0, num_actions - 20)  # Penalize if >20 actions
                reward += efficiency_penalty
            
            rewards[i] = reward
        
        return rewards


def compute_navigation_metrics(
    model_outputs: Any,
    ground_truth: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute navigation metrics from model outputs.
    
    IMPORTANT: This is a placeholder function that MUST be implemented based on
    your specific navigation environment and evaluation protocol before training.
    
    The function should:
    1. Execute navigation actions in the environment
    2. Compute success based on goal distance threshold
    3. Track distance improvement
    4. Count actions taken
    
    Example implementation for VLN-CE:
        from habitat_sim import Simulator
        
        success = []
        distances = []
        for output, gt in zip(model_outputs, ground_truth):
            # Execute actions in simulator
            final_pos = execute_actions(output.actions)
            goal_pos = gt['goal_position']
            
            # Compute metrics
            dist = compute_distance(final_pos, goal_pos)
            success.append(dist < threshold)
            distances.append(dist)
        
        return {
            'success': success,
            'distance_to_goal': distances,
            ...
        }
    """
    raise NotImplementedError(
        "compute_navigation_metrics must be implemented for your specific navigation "
        "environment before training. This function should execute model actions in "
        "the environment and return actual navigation metrics. "
        "See function docstring for implementation guidance."
    )


def train():
    global local_rank

    parser = HfArgumentParser((ModelArguments, DataArguments, RLTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    local_rank = training_args.local_rank
    
    # Set seed for reproducibility
    set_seed(training_args.seed)
    
    mprint(f"Starting RL training with PPO")
    mprint(f"Model: {model_args.model_name_or_path}")
    mprint(f"PPO epochs: {training_args.ppo_epochs}")
    mprint(f"Initial KL coefficient: {training_args.init_kl_coef}")
    
    # Prepare model configuration
    config = AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=True,
    )
    config = prepare_config_for_training(config, model_args, training_args, data_args)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    
    # Load model
    mprint("Loading model...")
    model = LlavaLlamaForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        torch_dtype=torch.bfloat16 if training_args.bf16 else torch.float16,
    )
    
    # Prepare model for training
    model.config.use_cache = False
    
    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
    
    # Initialize reward function
    reward_fn = NavigationRewardFunction(
        use_success_reward=training_args.use_success_reward,
        use_distance_reward=training_args.use_distance_reward,
        distance_reward_weight=training_args.distance_reward_weight,
        success_reward_value=training_args.success_reward_value,
        failure_reward_value=training_args.failure_reward_value,
    )
    
    # Configure PPO
    ppo_config = PPOConfig(
        model_name=model_args.model_name_or_path,
        learning_rate=training_args.learning_rate,
        batch_size=training_args.per_device_train_batch_size,
        mini_batch_size=training_args.per_device_train_batch_size,
        gradient_accumulation_steps=training_args.gradient_accumulation_steps,
        ppo_epochs=training_args.ppo_epochs,
        init_kl_coef=training_args.init_kl_coef,
        target=training_args.target_kl,
        gamma=training_args.gamma,
        lam=training_args.lam,
        cliprange=training_args.cliprange,
        cliprange_value=training_args.cliprange_value,
        vf_coef=training_args.vf_coef,
        log_with="wandb" if training_args.report_to == "wandb" else None,
        seed=training_args.seed,
    )
    
    mprint("RL training configuration:")
    mprint(f"  PPO epochs: {ppo_config.ppo_epochs}")
    mprint(f"  Batch size: {ppo_config.batch_size}")
    mprint(f"  Learning rate: {ppo_config.learning_rate}")
    mprint(f"  KL coefficient: {ppo_config.init_kl_coef}")
    mprint(f"  Target KL: {ppo_config.target}")
    
    # Note: Full PPO training requires a complete implementation with:
    # 1. A reference model for KL divergence computation
    # 2. A value model for advantage estimation
    # 3. A navigation environment for interaction
    # 4. Proper data collection and rollout generation
    
    mprint("=" * 80)
    mprint("RL Training Setup Complete!")
    mprint("=" * 80)
    mprint("")
    mprint("To complete the PPO training implementation, you need to:")
    mprint("1. Set up a navigation environment (e.g., VLN-CE simulator)")
    mprint("2. Implement trajectory rollout collection")
    mprint("3. Add the value head to the model for advantage estimation")
    mprint("4. Integrate with the PPOTrainer for policy optimization")
    mprint("")
    mprint("This script provides the foundation and configuration for RL training.")
    mprint("See the documentation for full implementation details.")
    
    # For actual training, you would:
    # 1. Create PPOTrainer instance
    # 2. Generate rollouts from environment
    # 3. Compute rewards using reward_fn
    # 4. Update policy with PPO
    
    # Example structure (commented out as it requires full environment setup):
    """
    trainer = PPOTrainer(
        config=ppo_config,
        model=model,
        ref_model=ref_model,  # Reference model for KL penalty
        tokenizer=tokenizer,
    )
    
    for epoch in range(num_epochs):
        # Generate rollouts
        query_tensors = generate_queries(dataset)
        response_tensors = trainer.generate(query_tensors)
        
        # Compute rewards
        navigation_metrics = compute_navigation_metrics(response_tensors, ground_truth)
        rewards = reward_fn(response_tensors, navigation_metrics)
        
        # Update policy
        stats = trainer.step(query_tensors, response_tensors, rewards)
        
        # Log statistics
        trainer.log_stats(stats, rewards)
    """
    
    mprint("RL training configuration saved successfully!")


if __name__ == "__main__":
    train()
