"""
ActivationFactory module creating PyTorch non-linear activation functions.
"""

import torch
import torch.nn as nn
from .exceptions import InvalidFeedForwardError


class ActivationFactory:
    """
    Factory for non-linear activation functions used in Feed Forward Networks.
    
    Supported Activations:
    - 'gelu': GPT-2 standard tanh-approximated GELU (default).
    - 'gelu_exact': Exact PyTorch GELU (approximate='none').
    - 'relu': Rectified Linear Unit.
    - 'silu' / 'swish': Sigmoid Linear Unit (used in Llama / Mistral).
    """

    @staticmethod
    def create(name: str = "gelu") -> nn.Module:
        """
        Instantiate activation nn.Module by name string.
        
        Args:
            name: Activation name string ('gelu', 'gelu_exact', 'relu', 'silu', 'swish').
            
        Returns:
            PyTorch nn.Module instance.
        """
        name_lower = name.lower()

        if name_lower in ["gelu", "gelu_tanh", "gpt2"]:
            return nn.GELU(approximate="tanh")
        elif name_lower in ["gelu_exact", "gelu_none"]:
            return nn.GELU(approximate="none")
        elif name_lower == "relu":
            return nn.ReLU()
        elif name_lower in ["silu", "swish"]:
            return nn.SiLU()
        else:
            raise InvalidFeedForwardError(
                f"Unsupported activation function '{name}'. "
                f"Valid activation functions: 'gelu', 'gelu_exact', 'relu', 'silu', 'swish'."
            )
