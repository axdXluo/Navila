# 强化学习后训练文档 (Reinforcement Learning Post-Training Documentation)

## 概述 (Overview)

本文档介绍如何对 NaVILA 模型进行强化学习后训练（Post-Training with Reinforcement Learning）。我们提供了两种主流的强化学习方法：

This document describes how to perform reinforcement learning post-training on the NaVILA model. We provide two mainstream RL approaches:

1. **PPO (Proximal Policy Optimization)**: 经典的策略梯度方法，通过与环境交互收集奖励信号来优化模型
2. **DPO (Direct Preference Optimization)**: 更简单的方法，直接从偏好数据（成功/失败样本对）学习，无需奖励模型

## 方法一：PPO 训练 (Method 1: PPO Training)

### 简介 (Introduction)

PPO 是一种强大的强化学习算法，通过以下机制优化导航策略：
- 与环境交互收集轨迹
- 基于导航成功率和距离改进计算奖励
- 使用策略梯度更新模型参数
- 通过 KL 散度约束防止过度偏离原始策略

### 使用方法 (Usage)

1. **准备预训练模型** (Prepare Pre-trained Model)
```bash
# 使用 SFT 训练好的模型作为起点
model_path="a8cheng/navila-llama3-8b-8f"
```

2. **启动训练** (Start Training)
```bash
# 设置环境变量
export GPUS_PER_NODE=8
export MASTER_PORT=29500

# 运行训练脚本
bash scripts/train/rl_ppo_8frames.sh
```

## 方法二：DPO 训练 (Method 2: DPO Training)

### 数据格式 (Data Format)

DPO 需要偏好对数据，每个样本包含成功和失败的轨迹对。

### 使用方法 (Usage)

```bash
export GPUS_PER_NODE=8
bash scripts/train/dpo_8frames.sh
```

## 参考文献 (References)

- PPO: [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- DPO: [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- NaVILA: [NaVILA: Legged Robot Vision-Language-Action Model](https://arxiv.org/abs/2412.04453)
