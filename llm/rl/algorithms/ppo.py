"""
Proximal Policy Optimization (PPO) algorithm with clipped surrogate loss.
"""

from typing import Any, Dict, Optional
import torch
from .base import RLAlgorithm, RLAlgorithmOutput


class PPOAlgorithm(RLAlgorithm):
    """
    PPO Clipped Surrogate Policy Gradient Optimizer.
    L_CLIP = - E [ min( r_t * A_t, clip(r_t, 1 - eps, 1 + eps) * A_t ) ]
    """

    def __init__(
        self,
        clip_range: float = 0.2,
        entropy_coef: float = 0.01,
        normalize_advantages: bool = True,
    ) -> None:
        self.clip_range = clip_range
        self.entropy_coef = entropy_coef
        self.normalize_advantages = normalize_advantages

    def compute_loss(
        self,
        summed_logprobs: torch.Tensor,       # (B,) or token level
        rewards: torch.Tensor,               # (B,)
        entropy: Optional[torch.Tensor] = None,
        old_logprobs: Optional[torch.Tensor] = None,
        token_logprobs: Optional[torch.Tensor] = None,
        old_token_logprobs: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> RLAlgorithmOutput:
        device = summed_logprobs.device
        rewards = rewards.to(device).float()

        # If old_logprobs is not provided, fall back to REINFORCE style ratio r=1
        if old_logprobs is None:
            old_logprobs = summed_logprobs.detach()

        advantages = rewards
        if self.normalize_advantages and advantages.numel() > 1:
            adv_std = advantages.std().clamp(min=1e-8)
            advantages = (advantages - advantages.mean()) / adv_std

        # Importance ratio: r(theta) = exp(log_pi(a|s) - log_pi_old(a|s))
        log_ratio = summed_logprobs - old_logprobs
        ratio = torch.exp(log_ratio)

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        ent_val = 0.0
        ent_loss = torch.tensor(0.0, device=device)
        if entropy is not None:
            ent_val = entropy.mean().item()
            ent_loss = -self.entropy_coef * entropy.mean()

        total_loss = policy_loss + ent_loss

        # Approximate KL between old and new policy
        with torch.no_grad():
            approx_kl = (old_logprobs - summed_logprobs).mean().item()
            clip_fraction = (torch.abs(ratio - 1.0) > self.clip_range).float().mean().item()

        metrics = {
            "policy_loss": policy_loss.item(),
            "total_loss": total_loss.item(),
            "mean_reward": rewards.mean().item(),
            "mean_ratio": ratio.mean().item(),
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
            "entropy": ent_val,
        }

        return RLAlgorithmOutput(
            policy_loss=policy_loss,
            total_loss=total_loss,
            metrics=metrics,
        )
