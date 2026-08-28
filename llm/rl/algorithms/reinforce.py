"""
REINFORCE policy gradient algorithm with baseline and entropy bonus.
"""

from typing import Any, Dict, Optional
import torch
from .base import RLAlgorithm, RLAlgorithmOutput


class REINFORCEAlgorithm(RLAlgorithm):
    """
    Standard REINFORCE policy gradient optimizer.
    L_policy = - (1 / N) * sum(A_i * log pi(tau_i)) - entropy_coef * H(pi)
    """

    def __init__(
        self,
        entropy_coef: float = 0.01,
        normalize_advantages: bool = True,
        use_running_baseline: bool = True,
        baseline_decay: float = 0.95,
    ) -> None:
        self.entropy_coef = entropy_coef
        self.normalize_advantages = normalize_advantages
        self.use_running_baseline = use_running_baseline
        self.baseline_decay = baseline_decay
        self.running_baseline = 0.0
        self.total_steps = 0

    def compute_loss(
        self,
        summed_logprobs: torch.Tensor,  # (B,)
        rewards: torch.Tensor,          # (B,)
        entropy: Optional[torch.Tensor] = None,  # (B,)
        old_logprobs: Optional[torch.Tensor] = None,
        token_logprobs: Optional[torch.Tensor] = None,
        old_token_logprobs: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> RLAlgorithmOutput:
        device = summed_logprobs.device
        rewards = rewards.to(device).float()

        # Compute baseline
        if self.use_running_baseline:
            batch_mean = rewards.mean().item()
            if self.total_steps == 0:
                self.running_baseline = batch_mean
            else:
                self.running_baseline = (
                    self.baseline_decay * self.running_baseline + (1.0 - self.baseline_decay) * batch_mean
                )
            self.total_steps += 1
            baseline = self.running_baseline
        else:
            baseline = 0.0

        advantages = rewards - baseline

        # Length-normalized policy log-probability (mean token logprob)
        if action_mask is not None:
            mask = action_mask[:, 1:] if action_mask.size(1) > 1 else action_mask
            mask_counts = mask.sum(dim=-1).clamp(min=1.0)
            norm_logprobs = summed_logprobs / mask_counts
        else:
            norm_logprobs = summed_logprobs

        # Policy gradient loss
        policy_loss = -(advantages * norm_logprobs).mean()

        # Entropy bonus (subtract entropy to maximize it)
        ent_val = 0.0
        ent_loss = torch.tensor(0.0, device=device)
        if entropy is not None:
            ent_val = entropy.mean().item()
            ent_loss = -self.entropy_coef * entropy.mean()

        total_loss = policy_loss + ent_loss

        metrics = {
            "policy_loss": policy_loss.item(),
            "total_loss": total_loss.item(),
            "mean_reward": rewards.mean().item(),
            "mean_advantage": advantages.mean().item(),
            "entropy": ent_val,
            "baseline": baseline,
        }

        return RLAlgorithmOutput(
            policy_loss=policy_loss,
            total_loss=total_loss,
            metrics=metrics,
        )
