"""
GradientClipper module for computing and clipping global parameter gradient 2-norms.
"""

from typing import Iterable, Union
import torch
import torch.nn as nn
from .exceptions import InvalidOptimizerError


class GradientClipper:
    """
    Utility module for gradient norm clipping to prevent exploding gradients during deep Transformer training.
    """

    @staticmethod
    def clip(
        parameters: Iterable[nn.Parameter],
        max_norm: float = 1.0,
        norm_type: float = 2.0,
    ) -> float:
        """
        Clip global gradient norm for an iterable of parameters in-place.
        
        Args:
            parameters: Iterable of PyTorch nn.Parameter instances.
            max_norm: Maximum allowed 2-norm threshold float (default: 1.0).
            norm_type: Type of the norm (default: 2.0).
            
        Returns:
            Total computed global gradient norm float.
        """
        if max_norm <= 0.0:
            raise InvalidOptimizerError(f"max_norm must be > 0.0, got {max_norm}")

        params = [p for p in parameters if p.requires_grad and p.grad is not None]
        if not params:
            return 0.0

        # Compute total global gradient norm and clip in-place using PyTorch utility
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm, norm_type=norm_type).item())

        return grad_norm
