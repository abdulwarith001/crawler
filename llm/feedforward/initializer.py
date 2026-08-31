"""
FeedForwardInitializer module supporting multiple weight initialization schemes for MLP linear projections.
"""

from typing import TYPE_CHECKING, Optional
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .feed_forward import GPTFeedForward
from .exceptions import FeedForwardError


class FeedForwardInitializer:
    """
    Weight Initialization engine for GPTFeedForward modules.
    
    Supported Schemes:
    - 'normal': GPT-2 standard Normal Distribution N(mean=0, std=0.02) for weights, zero bias.
    - 'uniform': Uniform Distribution U(-std, std) for weights, zero bias.
    - 'xavier_uniform': Glorot / Xavier Uniform Initialization.
    - 'kaiming_uniform': He / Kaiming Uniform Initialization.
    """

    @staticmethod
    def initialize(
        ffn: "GPTFeedForward",
        scheme: str = "normal",
        std: float = 0.02,
        seed: Optional[int] = None,
    ) -> None:
        """
        Apply requested initialization scheme to FFN linear projection layers in-place.
        
        Args:
            ffn: GPTFeedForward module instance.
            scheme: Initialization scheme string ('normal', 'uniform', 'xavier_uniform', etc.).
            std: Standard deviation for normal/uniform distributions (default: 0.02).
            seed: Optional random seed integer for reproducible initialization.
        """
        layers = []
        if hasattr(ffn, "is_swiglu") and ffn.is_swiglu:
            layers = [ffn.w_gate, ffn.w_up, ffn.w_down]
        elif hasattr(ffn, "c_fc") and hasattr(ffn, "c_proj"):
            layers = [ffn.c_fc, ffn.c_proj]
        else:
            raise FeedForwardError("Invalid GPTFeedForward instance passed to FeedForwardInitializer")

        if seed is not None:
            torch.manual_seed(seed)

        scheme_lower = scheme.lower()

        with torch.no_grad():
            for layer in layers:
                if scheme_lower == "normal":
                    nn.init.normal_(layer.weight, mean=0.0, std=std)
                elif scheme_lower == "uniform":
                    nn.init.uniform_(layer.weight, a=-std, b=std)
                elif scheme_lower in ["xavier_uniform", "glorot_uniform"]:
                    nn.init.xavier_uniform_(layer.weight)
                elif scheme_lower in ["kaiming_uniform", "he_uniform"]:
                    nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                else:
                    raise FeedForwardError(
                        f"Unsupported initialization scheme '{scheme}'. "
                        f"Valid schemes: 'normal', 'uniform', 'xavier_uniform', 'kaiming_uniform'."
                    )

                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
