"""
ResidualConnection module implementing identity residual additions (x + sublayer_output).
"""

import torch
import torch.nn as nn
from .exceptions import InvalidBlockError, ResidualMismatchError


class ResidualConnection(nn.Module):
    """
    Identity Residual Connection module for Transformer blocks.
    
    Mathematics:
        y = x + SubLayer(x)
        
    Provides an unobstructed identity gradient highway:
        d(x + SubLayer(x)) / dx = 1 + d(SubLayer(x)) / dx
    ensuring backpropagation gradients flow directly across deep 100+ layer networks without vanishing.
    """

    def forward(self, x: torch.Tensor, sublayer_output: torch.Tensor) -> torch.Tensor:
        """
        Add residual input tensor x to sublayer output tensor.
        
        Args:
            x: Input activation tensor of shape (batch_size, sequence_length, embedding_dim).
            sublayer_output: Sublayer output tensor of identical shape.
            
        Returns:
            Residual sum tensor of shape (batch_size, sequence_length, embedding_dim).
        """
        if not isinstance(x, torch.Tensor) or not isinstance(sublayer_output, torch.Tensor):
            raise InvalidBlockError("Both x and sublayer_output must be PyTorch torch.Tensor instances")

        if x.shape != sublayer_output.shape:
            raise ResidualMismatchError(
                f"Residual shape mismatch: input x shape {tuple(x.shape)} "
                f"does not match sublayer output shape {tuple(sublayer_output.shape)}"
            )

        # Identity residual addition: x + f(x)
        return x + sublayer_output
