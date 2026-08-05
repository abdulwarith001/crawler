"""
PositionalInitializer module supporting multiple weight initialization schemes for positional embeddings.
"""

from typing import Optional
import torch
import torch.nn as nn
from .exceptions import PositionalEmbeddingError


class PositionalInitializer:
    """
    Weight Initialization engine for LearnedPositionalEmbedding modules.
    
    Supported Schemes:
    - 'normal': GPT-2 / GPT-3 standard Normal Distribution N(mean=0, std=initializer_range).
    - 'uniform': Uniform Distribution U(-std, std).
    - 'xavier_uniform': Glorot / Xavier Uniform Initialization.
    - 'xavier_normal': Glorot / Xavier Normal Initialization.
    - 'kaiming_uniform': He / Kaiming Uniform Initialization.
    - 'kaiming_normal': He / Kaiming Normal Initialization.
    """

    @staticmethod
    def initialize(
        weight: nn.Parameter,
        scheme: str = "normal",
        std: float = 0.02,
        seed: Optional[int] = None,
    ) -> None:
        """
        Apply requested initialization scheme to positional embedding weight Parameter in-place.
        
        Args:
            weight: PyTorch nn.Parameter embedding weight tensor.
            scheme: Initialization scheme string ('normal', 'uniform', 'xavier_uniform', etc.).
            std: Standard deviation for normal/uniform distributions (default: 0.02).
            seed: Optional random seed integer for reproducible initialization.
        """
        if not isinstance(weight, (nn.Parameter, torch.Tensor)):
            raise PositionalEmbeddingError("weight must be a PyTorch nn.Parameter or Tensor")

        if seed is not None:
            torch.manual_seed(seed)

        scheme_lower = scheme.lower()

        with torch.no_grad():
            if scheme_lower == "normal":
                nn.init.normal_(weight, mean=0.0, std=std)
            elif scheme_lower == "uniform":
                nn.init.uniform_(weight, a=-std, b=std)
            elif scheme_lower in ["xavier_uniform", "glorot_uniform"]:
                nn.init.xavier_uniform_(weight)
            elif scheme_lower in ["xavier_normal", "glorot_normal"]:
                nn.init.xavier_normal_(weight)
            elif scheme_lower in ["kaiming_uniform", "he_uniform"]:
                nn.init.kaiming_uniform_(weight, nonlinearity="linear")
            elif scheme_lower in ["kaiming_normal", "he_normal"]:
                nn.init.kaiming_normal_(weight, nonlinearity="linear")
            else:
                raise PositionalEmbeddingError(
                    f"Unsupported initialization scheme '{scheme}'. "
                    f"Valid schemes: 'normal', 'uniform', 'xavier_uniform', 'xavier_normal', 'kaiming_uniform', 'kaiming_normal'."
                )
