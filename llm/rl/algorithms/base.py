"""
Base interface for RL policy gradient algorithms.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import torch


@dataclass
class RLAlgorithmOutput:
    """
    Standard output container from an RL algorithm loss computation.
    """
    policy_loss: torch.Tensor
    total_loss: torch.Tensor
    metrics: Dict[str, float] = field(default_factory=dict)


class RLAlgorithm(ABC):
    """
    Abstract interface for RL algorithms (REINFORCE, PPO, etc.).
    """

    @abstractmethod
    def compute_loss(
        self,
        summed_logprobs: torch.Tensor,
        rewards: torch.Tensor,
        entropy: Optional[torch.Tensor] = None,
        old_logprobs: Optional[torch.Tensor] = None,
        token_logprobs: Optional[torch.Tensor] = None,
        old_token_logprobs: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> RLAlgorithmOutput:
        pass
