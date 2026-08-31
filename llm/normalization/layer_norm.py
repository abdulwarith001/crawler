"""
GPTLayerNorm module implementing Layer Normalization over hidden activation dimensions.
"""

import os
from typing import Union
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from .config import LayerNormConfig
from .exceptions import InvalidNormalizationError
from .initializer import LayerNormInitializer
from .validator import validate_layernorm_input


class GPTLayerNorm(nn.Module):
    """
    Production Layer Normalization module for custom GPT models.
    
    Responsibilities:
    - Normalizes activations over the final embedding dimension d_model to zero mean (mu = 0) and unit variance (std = 1).
    - Applies learnable scale (gamma) and shift (beta) parameters: y = gamma * (x - mu) / sqrt(var + eps) + beta.
    - Serves as the Pre-LayerNorm block in modern GPT-2, GPT-3, Llama architectures.
    
    Shape Transformations:
        Input:  (batch_size, context_length, d_model)  e.g., torch.Size([32, 512, 768])
        Output: (batch_size, context_length, d_model)  e.g., torch.Size([32, 512, 768])
    """

    def __init__(self, config: Union[ModelConfig, LayerNormConfig]) -> None:
        """
        Initialize GPTLayerNorm module.
        
        Args:
            config: ModelConfig or LayerNormConfig instance.
        """
        super().__init__()

        if isinstance(config, ModelConfig):
            self.config = LayerNormConfig.from_model_config(config)
        elif isinstance(config, LayerNormConfig):
            self.config = config
        else:
            raise InvalidNormalizationError(f"Unsupported config type: {type(config)}")

        # 1. Instantiate Normalization backend (LayerNorm or RMSNorm)
        self.is_rms = self.config.norm_type.lower() in ["rmsnorm", "rms_norm"]
        if self.is_rms:
            from .rms_norm import GPTRMSNorm
            self.layer_norm = GPTRMSNorm(
                config=self.config.embedding_dim,
                eps=self.config.eps,
                elementwise_affine=self.config.elementwise_affine,
            )
        else:
            self.layer_norm = nn.LayerNorm(
                normalized_shape=self.config.embedding_dim,
                eps=self.config.eps,
                elementwise_affine=self.config.elementwise_affine,
            )
            # Apply default parameter initialization (gamma = 1.0, beta = 0.0)
            LayerNormInitializer.initialize(self)

    @property
    def weight(self) -> Union[nn.Parameter, None]:
        """
        Expose learnable scale Parameter matrix (gamma).
        
        Shape: (embedding_dim,)
        """
        return self.layer_norm.weight

    @property
    def bias(self) -> Union[nn.Parameter, None]:
        """
        Expose learnable shift Parameter matrix (beta).
        
        Shape: (embedding_dim,) or None if elementwise_affine=False or RMSNorm
        """
        return getattr(self.layer_norm, "bias", None)

    @property
    def embedding_dim(self) -> int:
        """Return normalized embedding dimension d_model."""
        return self.config.embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass normalizing input activations over the final embedding dimension.
        
        Args:
            x: Input activation tensor of shape (..., embedding_dim).
            
        Returns:
            Normalized activation tensor of identical shape (..., embedding_dim).
        """
        # Validate activation tensor dimensions and data types
        validate_layernorm_input(x, self.config.embedding_dim)

        # Apply Normalization over final dimension: (..., d_model) -> (..., d_model)
        return self.layer_norm(x)

    def save_weights(self, file_path: str) -> None:
        """Save layer norm state_dict weights to file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        torch.save(self.state_dict(), file_path)

    def load_weights(self, file_path: str) -> None:
        """Load layer norm state_dict weights from file."""
        state_dict = torch.load(file_path, weights_only=True)
        self.load_state_dict(state_dict)
