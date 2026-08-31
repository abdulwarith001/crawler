"""
Group Relative Policy Optimization (GRPO) algorithm for Reinforcement Learning with Verifiable Rewards (RLVR / DeepSeek-R1).
"""

from typing import Any, Dict, List, Optional
import torch
import torch.nn as nn
from .base import RLAlgorithm, RLAlgorithmOutput


class GRPOAlgorithm(RLAlgorithm):
    """
    Group Relative Policy Optimization (GRPO) Policy Optimizer.
    
    Key Innovations:
    1. Value-Free: Eliminates the Critic/Value neural network by computing advantages
       directly from the relative reward distribution across a group of G sampled outputs.
    2. Advantage normalization across group G:
       A_i = (r_i - mean(R_group)) / (std(R_group) + eps)
    3. Clipped Surrogate Objective with token-level KL penalty against Reference Model:
       L_GRPO = - 1/G * sum_i min( ratio_i * A_i, clip(ratio_i, 1-eps, 1+eps) * A_i )
    """

    def __init__(
        self,
        group_size: int = 4,
        clip_range: float = 0.2,
        kl_weight: float = 0.04,
        entropy_coef: float = 0.001,
        eps: float = 1e-8,
    ) -> None:
        """
        Initialize GRPOAlgorithm.
        
        Args:
            group_size: Number of candidate completions G sampled per prompt (default: 4).
            clip_range: PPO-style surrogate clipping boundary epsilon (default: 0.2).
            kl_weight: KL divergence penalty coefficient beta (default: 0.04).
            entropy_coef: Entropy bonus coefficient (default: 0.001).
            eps: Epsilon floor for standard deviation division (default: 1e-8).
        """
        self.group_size = group_size
        self.clip_range = clip_range
        self.kl_weight = kl_weight
        self.entropy_coef = entropy_coef
        self.eps = eps

    def compute_group_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        """
        Compute normalized relative advantages across candidate groups of size G.
        
        Args:
            rewards: Reward tensor of shape (B,) or (num_prompts * G,).
            
        Returns:
            Normalized advantage tensor of shape (B,).
        """
        device = rewards.device
        rewards = rewards.float()
        total_samples = rewards.size(0)

        # If batch size divides by group_size, reshape to (num_prompts, G)
        if total_samples % self.group_size == 0 and total_samples > 0:
            num_prompts = total_samples // self.group_size
            group_rewards = rewards.view(num_prompts, self.group_size)
            group_mean = group_rewards.mean(dim=1, keepdim=True)
            group_std = group_rewards.std(dim=1, keepdim=True).clamp(min=self.eps)
            group_advantages = (group_rewards - group_mean) / group_std
            return group_advantages.view(-1)

        # Fallback to global standardization
        adv_std = rewards.std().clamp(min=self.eps) if rewards.numel() > 1 else torch.tensor(1.0, device=device)
        return (rewards - rewards.mean()) / adv_std

    def compute_loss(
        self,
        summed_logprobs: torch.Tensor,
        rewards: torch.Tensor,
        entropy: Optional[torch.Tensor] = None,
        old_logprobs: Optional[torch.Tensor] = None,
        token_logprobs: Optional[torch.Tensor] = None,
        ref_token_logprobs: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> RLAlgorithmOutput:
        """
        Compute GRPO policy loss and token-level KL divergence.
        """
        device = summed_logprobs.device
        rewards = rewards.to(device).float()

        # 1. Compute Group-Relative Advantages
        advantages = self.compute_group_advantages(rewards)

        # 2. Importance Ratio: ratio = exp(log_pi - log_pi_old)
        if old_logprobs is None:
            old_logprobs = summed_logprobs.detach()

        log_ratio = summed_logprobs - old_logprobs
        ratio = torch.exp(log_ratio)

        # 3. Clipped Surrogate Objective
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        # 4. Token-level KL Divergence against Reference Model
        kl_loss = torch.tensor(0.0, device=device)
        kl_val = 0.0
        if token_logprobs is not None and ref_token_logprobs is not None:
            # D_KL = exp(log_ref - log_pi) - (log_ref - log_pi) - 1  (Schulman unbiased estimator)
            log_diff = ref_token_logprobs - token_logprobs
            kl_per_token = torch.exp(log_diff) - log_diff - 1.0
            if action_mask is not None:
                kl_per_token = kl_per_token * action_mask
                kl_loss = kl_per_token.sum() / action_mask.sum().clamp(min=1.0)
            else:
                kl_loss = kl_per_token.mean()
            kl_val = float(kl_loss.item())

        # 5. Entropy Regularization
        ent_loss = torch.tensor(0.0, device=device)
        ent_val = 0.0
        if entropy is not None:
            ent_val = float(entropy.mean().item())
            ent_loss = -self.entropy_coef * entropy.mean()

        total_loss = policy_loss + self.kl_weight * kl_loss + ent_loss

        return RLAlgorithmOutput(
            policy_loss=policy_loss,
            total_loss=total_loss,
            metrics={
                "grpo_policy_loss": round(float(policy_loss.item()), 4),
                "grpo_kl_div": round(kl_val, 4),
                "grpo_entropy": round(ent_val, 4),
                "reward_mean": round(float(rewards.mean().item()), 4),
                "reward_std": round(float(rewards.std().item() if rewards.numel() > 1 else 0.0), 4),
                "advantage_mean": round(float(advantages.mean().item()), 4),
            },
        )
