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
Direct Preference Optimization (DPO) Training Script for NaVILA Model

This script implements DPO-based reinforcement learning for the NaVILA model,
which is simpler than PPO and doesn't require a reward model or value function.
DPO directly optimizes the policy using preference data (successful vs failed trajectories).
"""

import copy
import logging
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import transformers
from torch.utils.data import Dataset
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
from llava.data import make_supervised_data_module
from llava.mm_utils import process_image
from llava.model import *
from llava.train.args import DataArguments, ModelArguments, TrainingArguments
from llava.train.llava_trainer import VILADPOTrainer
from llava.train.utils import (
    get_checkpoint_path,
    mprint,
    prepare_config_for_training,
)
from llava.trl.trainer.utils import DPODataCollatorWithPadding

local_rank = None

if "WANDB_PROJECT" not in os.environ:
    os.environ["WANDB_PROJECT"] = "NAVILA-DPO"


@dataclass
class DPOTrainingArguments(TrainingArguments):
    """
    Extended training arguments for DPO training.
    """
    beta: float = field(
        default=0.1,
        metadata={"help": "DPO beta parameter (KL penalty coefficient)"}
    )
    label_smoothing: float = field(
        default=0.0,
        metadata={"help": "Label smoothing parameter for robust DPO"}
    )
    loss_type: str = field(
        default="sigmoid",
        metadata={"help": "DPO loss type: sigmoid, hinge, ipo, or kto"}
    )
    dpo_use_preference_data: bool = field(
        default=True,
        metadata={"help": "Use preference-based data format (chosen/rejected pairs)"}
    )


class NavigationDPODataset(Dataset):
    """
    Dataset for DPO training with navigation trajectories.
    
    Each sample contains:
    - prompt: Navigation instruction
    - chosen: Successful navigation trajectory
    - rejected: Failed navigation trajectory
    - images/videos: Visual observations
    """
    
    def __init__(
        self,
        data_mixture: str,
        tokenizer: transformers.PreTrainedTokenizer,
        data_args: DataArguments,
    ):
        super(Dataset, self).__init__()
        
        # Load dataset
        if data_mixture in datasets_mixture.DATASETS_LEGACY:
            data_path = datasets_mixture.DATASETS_LEGACY[data_mixture].data_path
            self.image_folder = datasets_mixture.DATASETS_LEGACY[data_mixture].image_path
        else:
            # For custom DPO datasets
            data_path = data_mixture
            self.image_folder = None
        
        # Load data
        import json
        if data_path.endswith(".jsonl"):
            with open(data_path) as f:
                self.list_data_dict = [json.loads(line) for line in f]
        else:
            with open(data_path) as f:
                self.list_data_dict = json.load(f)
        
        mprint(f"Loaded {len(self.list_data_dict)} DPO training samples")
        
        self.tokenizer = tokenizer
        self.data_args = data_args
    
    def __len__(self):
        return len(self.list_data_dict)
    
    @property
    def lengths(self):
        """Estimate token lengths for each sample."""
        length_list = []
        for sample in self.list_data_dict:
            # Estimate length based on instruction and responses
            img_tokens = 128 if "image" in sample or "video" in sample else 0
            prompt_len = len(sample.get("prompt", "").split())
            chosen_len = len(sample.get("chosen", "").split())
            rejected_len = len(sample.get("rejected", "").split())
            total_len = prompt_len + max(chosen_len, rejected_len) + img_tokens
            length_list.append(total_len)
        return length_list
    
    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        """
        Get a training sample.
        
        Expected data format:
        {
            'prompt': 'Navigate to the kitchen',
            'chosen': 'Go forward 3 steps, turn left, go forward 2 steps',
            'rejected': 'Turn right, go forward 1 step',  # Failed attempt
            'image': 'path/to/image.jpg' or 'video': 'path/to/video.mp4',
            'success_chosen': True,
            'success_rejected': False
        }
        """
        sample = self.list_data_dict[i]
        
        # Get visual data
        images = []
        if "image" in sample:
            image_file = sample["image"]
            if self.image_folder:
                image_path = os.path.join(self.image_folder, image_file)
            else:
                image_path = image_file
            images = [process_image(image_path, self.data_args)]
        elif "video" in sample:
            # Video processing not yet implemented in this example
            # In production, use the video processing from llava.data.dataset
            # For now, raise an error to make the limitation explicit
            raise NotImplementedError(
                "Video processing for DPO training is not yet implemented. "
                "Please extract video frames to images first, or implement "
                "video frame extraction using the llava.data.dataset video processing pipeline."
            )
        
        return {
            "prompt": sample["prompt"],
            "chosen": sample.get("chosen", ""),
            "rejected": sample.get("rejected", ""),
            "images": images,
        }


def train():
    global local_rank

    parser = HfArgumentParser((ModelArguments, DataArguments, DPOTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    local_rank = training_args.local_rank
    
    # Set seed for reproducibility
    set_seed(training_args.seed)
    
    mprint(f"Starting DPO training for NaVILA")
    mprint(f"Model: {model_args.model_name_or_path}")
    mprint(f"Beta: {training_args.beta}")
    mprint(f"Loss type: {training_args.loss_type}")
    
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
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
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
    
    # Load or create reference model
    mprint("Creating reference model...")
    ref_model = LlavaLlamaForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        torch_dtype=torch.bfloat16 if training_args.bf16 else torch.float16,
    )
    ref_model.eval()
    
    # Prepare dataset
    # For actual DPO training, you need a dataset with chosen/rejected pairs
    # This is a placeholder that shows the expected structure
    mprint("Preparing DPO dataset...")
    
    if training_args.dpo_use_preference_data:
        # Use custom DPO dataset
        train_dataset = NavigationDPODataset(
            data_mixture=data_args.data_mixture,
            tokenizer=tokenizer,
            data_args=data_args,
        )
        
        # Compute sample lengths for the sampler
        training_args.sample_lens = [len(train_dataset)]
    else:
        # Fall back to standard dataset
        data_module = make_supervised_data_module(
            tokenizer=tokenizer,
            data_args=data_args,
            training_args=training_args,
        )
        train_dataset = data_module["train_dataset"]
    
    # Prepare data collator
    from llava.train.train import DPODataCollator
    
    data_collator = DPODataCollator(
        tokenizer=tokenizer,
        pad_token_id=tokenizer.pad_token_id,
        label_pad_token_id=IGNORE_INDEX,
    )
    
    # Initialize DPO trainer
    mprint("Initializing DPO trainer...")
    trainer = VILADPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        beta=training_args.beta,
        train_dataset=train_dataset,
        eval_dataset=None,
        tokenizer=tokenizer,
        data_collator=data_collator,
        max_length=training_args.model_max_length,
        max_prompt_length=training_args.model_max_length // 2,
        loss_type=training_args.loss_type,
        label_smoothing=training_args.label_smoothing,
    )
    
    mprint("=" * 80)
    mprint("DPO Training Configuration:")
    mprint(f"  Model: {model_args.model_name_or_path}")
    mprint(f"  Beta (KL penalty): {training_args.beta}")
    mprint(f"  Loss type: {training_args.loss_type}")
    mprint(f"  Learning rate: {training_args.learning_rate}")
    mprint(f"  Batch size: {training_args.per_device_train_batch_size}")
    mprint(f"  Gradient accumulation: {training_args.gradient_accumulation_steps}")
    mprint(f"  Training samples: {len(train_dataset)}")
    mprint("=" * 80)
    
    # Train the model
    mprint("Starting DPO training...")
    trainer.train()
    
    # Save the final model
    mprint("Saving final model...")
    trainer.save_model()
    
    mprint("DPO training completed successfully!")


if __name__ == "__main__":
    train()
