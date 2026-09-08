"""
Process Reward Model (PRM) & Step Reward Aggregator for Step-Level Reasoning Verification.

Implements:
- ProcessRewardModel: 2-layer MLP scoring head predicting step validity [-1.0, +1.0].
- StepRewardAggregator: Combines step-level process signals with terminal verifier rewards,
  enforcing strict priority so no PRM score can override an objective test failure.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PRMConfig:
    """
    Configuration options for Process Reward Model.
    
    Attributes:
        d_model: Input hidden representation dimension (default: 256).
        hidden_dim: Intermediate projection dimension (default: 128).
        dropout: Dropout rate (default: 0.1).
        lambda_prm: Weight multiplier for step scores relative to terminal reward (default: 0.2).
    """
    d_model: int = 256
    hidden_dim: int = 128
    dropout: float = 0.1
    lambda_prm: float = 0.2


class ProcessRewardModel(nn.Module):
    """
    Lightweight scoring head predicting step validity scores in [-1.0, +1.0]
    for intermediate reasoning steps.
    """

    def __init__(self, config: Optional[PRMConfig] = None) -> None:
        super().__init__()
        self.config = config or PRMConfig()

        d_model = self.config.d_model
        hidden_dim = self.config.hidden_dim

        # 2-layer MLP scoring head: d_model -> hidden_dim -> 1
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),  # Bounds step score strictly to [-1.0, +1.0]
        )

    def forward(self, step_representations: torch.Tensor) -> torch.Tensor:
        """
        Score a sequence of step-level representation vectors.
        
        Args:
            step_representations: Tensor of shape (batch_size, num_steps, d_model)
                                  or (num_steps, d_model).
                                  
        Returns:
            step_scores: Tensor of shape (batch_size, num_steps) or (num_steps,)
                         with values in [-1.0, +1.0].
        """
        original_dim = step_representations.dim()
        if original_dim == 2:
            step_representations = step_representations.unsqueeze(0)

        # Output shape: (batch_size, num_steps, 1) -> squeezed to (batch_size, num_steps)
        scores = self.mlp(step_representations).squeeze(-1)

        if original_dim == 2:
            return scores.squeeze(0)
        return scores


class StepRewardAggregator:
    """
    Combines step-level PRM evaluations with the terminal ground-truth verifier outcome.
    
    Rule:
        If terminal verifier fails (tests broken), the overall score is strictly capped
        below any passing solution, guaranteeing that PRM never overrides objective truth.
    """

    def __init__(self, lambda_prm: float = 0.2, failure_penalty_cap: float = 0.4) -> None:
        self.lambda_prm = lambda_prm
        self.failure_penalty_cap = failure_penalty_cap

    def aggregate(
        self,
        terminal_passed: bool,
        terminal_reward: float,
        step_scores: List[float],
    ) -> Dict[str, float]:
        """
        Aggregate terminal verifier outcome with intermediate step PRM scores.
        
        Args:
            terminal_passed: Whether unit tests / symbolic verifier passed.
            terminal_reward: Terminal verifier reward (e.g. 1.0 for pass, 0.0 for fail).
            step_scores: List of float scores for each reasoning step [-1.0, 1.0].
            
        Returns:
            Dictionary containing 'combined_score', 'process_mean', and 'terminal_reward'.
        """
        process_mean = sum(step_scores) / len(step_scores) if step_scores else 0.0

        if terminal_passed:
            # Passing candidate: base reward + bonus for clean reasoning quality
            # Range: [1.0 - lambda, 1.0 + lambda] -> e.g. [0.8, 1.2]
            combined = terminal_reward + (self.lambda_prm * process_mean)
        else:
            # Failing candidate: strictly capped below failure_penalty_cap (e.g. <= 0.4)
            # Normalizes process_mean [-1, 1] to [0.0, failure_penalty_cap]
            normalized_process = (process_mean + 1.0) / 2.0  # [0.0, 1.0]
            combined = normalized_process * self.failure_penalty_cap

        return {
            "combined_score": round(combined, 4),
            "process_mean": round(process_mean, 4),
            "terminal_reward": round(terminal_reward, 4),
            "terminal_passed": 1.0 if terminal_passed else 0.0,
        }
