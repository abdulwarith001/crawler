"""
GPTRMSNorm module implementing Root Mean Square Layer Normalization.
"""

import os
from typing import Optional, Union
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from .config import LayerNormConfig
from .exceptions import InvalidNormalizationError
from .validator import validate_layernorm_input


class GPTRMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm) module.
    
    Used in modern LLM architectures (Llama 2/3, Mistral, Qwen, DeepSeek).
    RMSNorm simplifies standard LayerNorm by removing the mean-centering step and
    learnable shift (beta), enforcing scaling directly by root-mean-square:
        y = (x / RMS(x)) * gamma
        where RMS(x) = sqrt(mean(x^2) + eps)
        
    Benefits:
    - 10% to 50% faster than standard LayerNorm.
    - Preserves scale-invariance while reducing parameter overhead (no bias).
    
    Shape Transformations:
        Input:  (batch_size, sequence_length, d_model)
        Output: (batch_size, sequence_length, d_model)
    """

    def __init__(
        self,
        config: Union[ModelConfig, LayerNormConfig, int],
        eps: Optional[float] = None,
        elementwise_affine: bool = True,
    ) -> None:
        """
        Initialize GPTRMSNorm module.
        
        Args:
            config: ModelConfig, LayerNormConfig, or integer embedding_dim.
            eps: Epsilon threshold for numerical stability (overrides config if provided).
            elementwise_affine: Whether to learn scale parameter gamma (default: True).
        """
        super().__init__()

        if isinstance(config, int):
            self.dim = config
            self.eps = eps if eps is not None else 1e-6
            self.elementwise_affine = elementwise_affine
        elif isinstance(config, ModelConfig):
            self.dim = config.embedding_dim
            self.eps = eps if eps is not None else config.layer_norm_eps
            self.elementwise_affine = True
        elif isinstance(config, LayerNormConfig):
            self.dim = config.embedding_dim
            self.eps = eps if eps is not None else config.eps
            self.elementwise_affine = config.elementwise_affine
        else:
            raise InvalidNormalizationError(f"Unsupported config type: {type(config)}")

        if self.dim <= 0:
            raise InvalidNormalizationError(f"embedding_dim must be > 0, got {self.dim}")
        if self.eps <= 0.0:
            raise InvalidNormalizationError(f"eps must be > 0.0, got {self.eps}")

        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.dim))
        else:
            self.register_parameter("weight", None)

    @property
    def bias(self) -> None:
        """RMSNorm does not have a bias term."""
        return None

    @property
    def embedding_dim(self) -> int:
        """Return normalized hidden dimension size."""
        return self.dim

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """Compute RMS normalized tensor."""
        # Mean of squares over last dimension + eps
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass normalizing input activations over the final embedding dimension.
        
        Args:
            x: Input activation tensor of shape (..., embedding_dim).
            
        Returns:
            RMS normalized activation tensor of identical shape.
        """
        validate_layernorm_input(x, self.dim)

        output = self._norm(x.float()).type_as(x)
        if self.weight is not None:
            output = output * self.weight
        return output

    def save_weights(self, file_path: str) -> None:
        """Save RMSNorm state_dict weights to file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        torch.save(self.state_dict(), file_path)

    def load_weights(self, file_path: str) -> None:
        """Load RMSNorm state_dict weights from file."""
        state_dict = torch.load(file_path, weights_only=True)
        self.load_state_dict(state_dict)
