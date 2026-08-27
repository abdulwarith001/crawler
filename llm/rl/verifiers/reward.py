"""
Reward computation and credit assignment engine for Stage 4 Verifiable RL.
Supports binary, partial, shaped rewards and episode/attempt/token level credit assignment.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from .base import VerificationResult


@dataclass
class RewardConfig:
    mode: str = "partial"  # binary, partial, shaped
    success_reward: float = 1.0
    failure_reward: float = 0.0
    timeout_penalty: float = -0.2
    runtime_error_penalty: float = -0.1
    credit_assignment_mode: str = "episode"  # episode, attempt, token


class RewardEngine:
    """
    Computes rewards and assigns credit across attempts and trajectories.
    """

    def __init__(self, config: Optional[RewardConfig] = None) -> None:
        self.config = config or RewardConfig()

    def compute_attempt_reward(self, result: VerificationResult) -> float:
        if self.config.mode == "binary":
            return self.config.success_reward if result.passed else self.config.failure_reward

        elif self.config.mode == "partial":
            return float(result.reward)

        elif self.config.mode == "shaped":
            base = float(result.reward)
            status = result.test_results.get("status", "")
            if status == "TIMEOUT":
                base += self.config.timeout_penalty
            elif status in ("RUNTIME_ERROR", "SYNTAX_ERROR"):
                base += self.config.runtime_error_penalty
            return max(-1.0, min(1.0, base))

        return float(result.reward)

    def assign_trajectory_rewards(self, results: List[VerificationResult]) -> List[float]:
        """
        Assigns reward values to each step attempt based on configured credit assignment mode.
        """
        attempt_rewards = [self.compute_attempt_reward(r) for r in results]
        if not attempt_rewards:
            return []

        if self.config.credit_assignment_mode == "episode":
            # Final attempt outcome / maximum outcome across episode
            final_reward = attempt_rewards[-1]
            return [final_reward] * len(attempt_rewards)

        elif self.config.credit_assignment_mode == "attempt":
            # Each attempt is credited according to its own outcome
            return attempt_rewards

        elif self.config.credit_assignment_mode == "token":
            # For token-level, assign attempt rewards as sequence base
            return attempt_rewards

        return attempt_rewards
