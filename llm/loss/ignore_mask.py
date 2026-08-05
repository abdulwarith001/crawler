"""
IgnoreMask module managing padding token masking and valid vs ignored token metrics.
"""

from typing import Tuple
import torch
from .exceptions import InvalidLossError


class IgnoreMask:
    """
    Utility module for managing target token masking (e.g. ignore_index=-100 for padding tokens).
    """

    @staticmethod
    def compute_mask(
        targets: torch.Tensor,
        ignore_index: int = -100,
    ) -> Tuple[torch.Tensor, int, int]:
        """
        Compute valid token boolean mask and count valid vs ignored token metrics.
        
        Args:
            targets: Target token ID tensor of shape (..., L).
            ignore_index: Target token ID to ignore (default: -100).
            
        Returns:
            Tuple of (valid_mask_tensor, valid_token_count, ignored_token_count).
        """
        if not isinstance(targets, torch.Tensor):
            raise InvalidLossError("Input targets must be a PyTorch torch.Tensor")

        valid_mask = targets != ignore_index
        valid_tokens = int(valid_mask.sum().item())
        ignored_tokens = targets.numel() - valid_tokens

        return valid_mask, valid_tokens, ignored_tokens
