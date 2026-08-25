"""
DPO Real-Time Metrics Tracking Module.
"""

from typing import Any, Dict
import torch


class DPOMetricsTracker:
    """
    Computes and formats real-time metrics for DPO training and evaluation.
    """

    @staticmethod
    def compute_reward_metrics(
        beta: float,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        ref_chosen_logps: torch.Tensor,
        ref_rejected_logps: torch.Tensor,
    ) -> Dict[str, float]:
        with torch.no_grad():
            chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
            rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
            reward_margins = chosen_rewards - rejected_rewards
            accuracy = (chosen_rewards > rejected_rewards).float().mean()

            chosen_drift = (policy_chosen_logps - ref_chosen_logps).mean()
            rejected_drift = (policy_rejected_logps - ref_rejected_logps).mean()

        return {
            "chosen_reward": round(chosen_rewards.mean().item(), 4),
            "rejected_reward": round(rejected_rewards.mean().item(), 4),
            "reward_margin": round(reward_margins.mean().item(), 4),
            "accuracy": round(accuracy.item(), 4),
            "chosen_logprob_drift": round(chosen_drift.item(), 4),
            "rejected_logprob_drift": round(rejected_drift.item(), 4),
        }
