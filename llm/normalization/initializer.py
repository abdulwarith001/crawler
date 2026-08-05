"""
LayerNormInitializer module initializing Layer Normalization scale (gamma=1) and shift (beta=0) parameters.
"""

from typing import TYPE_CHECKING
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .layer_norm import GPTLayerNorm
from .exceptions import LayerNormError


class LayerNormInitializer:
    """
    Weight Initialization engine for GPTLayerNorm modules.
    
    Initializes:
    - gamma (weight scale) -> 1.0 (identity scaling)
    - beta (bias shift) -> 0.0 (zero bias shift)
    """

    @staticmethod
    def initialize(layer_norm: "GPTLayerNorm") -> None:
        """
        Initialize GPTLayerNorm parameters in-place (gamma=1, beta=0).
        
        Args:
            layer_norm: GPTLayerNorm module instance.
        """
        if not hasattr(layer_norm, "layer_norm"):
            raise LayerNormError("Invalid GPTLayerNorm instance passed to LayerNormInitializer")

        with torch.no_grad():
            if layer_norm.layer_norm.weight is not None:
                nn.init.ones_(layer_norm.layer_norm.weight)

            if layer_norm.layer_norm.bias is not None:
                nn.init.zeros_(layer_norm.layer_norm.bias)
