"""
GPTLossStatistics module for computing statistical metrics (loss, perplexity, valid vs ignored tokens).
"""

import math
from typing import Any, Dict
import torch

from .ignore_mask import IgnoreMask


class GPTLossStatistics:
    """
    Statistical profiler for Cross Entropy Loss calculations and target token metrics.
    """

    @staticmethod
    def compute(
        loss_tensor: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = -100,
        reduction: str = "mean",
    ) -> Dict[str, Any]:
        """
        Compute statistical diagnostics for Cross Entropy Loss pass.
        
        Args:
            loss_tensor: Computed loss tensor.
            targets: Target token ID tensor.
            ignore_index: Ignored token ID integer.
            reduction: Reduction mode string.
            
        Returns:
            Dictionary containing loss metrics and perplexity.
        """
        loss_val = float(loss_tensor.item()) if loss_tensor.dim() == 0 else float(loss_tensor.mean().item())

        _, valid_tokens, ignored_tokens = IgnoreMask.compute_mask(targets, ignore_index=ignore_index)
        total_tokens = targets.numel()

        # Perplexity = exp(CrossEntropyLoss)
        try:
            perplexity = round(math.exp(loss_val), 4) if loss_val < 20.0 else float("inf")
        except OverflowError:
            perplexity = float("inf")

        avg_token_loss = round(loss_val / max(valid_tokens, 1) if reduction == "sum" else loss_val, 6)

        return {
            "loss": round(loss_val, 6),
            "perplexity": perplexity,
            "average_token_loss": avg_token_loss,
            "valid_tokens": valid_tokens,
            "ignored_tokens": ignored_tokens,
            "total_tokens": total_tokens,
            "reduction": reduction,
        }
