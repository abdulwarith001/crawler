"""
LanguageModelHead module projecting hidden activation dimensions to unnormalized vocabulary logits.
"""

from typing import Union
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from .config import GPTConfig
from .exceptions import InvalidGPTConfigError


class LanguageModelHead(nn.Module):
    """
    Language Modeling Head module for custom GPT models.
    
    Transforms normalized decoder hidden activations (B, L, d_model) into unnormalized
    vocabulary prediction logits (B, L, vocab_size).
    
    Note:
        No activation function or softmax is applied here; raw logits are returned to allow
        numerically stable computation of PyTorch nn.CrossEntropyLoss or top-k / nucleus sampling.
    """

    def __init__(self, config: Union[ModelConfig, GPTConfig]) -> None:
        """
        Initialize LanguageModelHead module.
        
        Args:
            config: ModelConfig or GPTConfig instance.
        """
        super().__init__()

        if isinstance(config, ModelConfig):
            self.model_config = config
            self.config = GPTConfig.from_model_config(config)
        elif isinstance(config, GPTConfig):
            self.config = config
            self.model_config = ModelConfig(
                vocab_size=config.vocab_size,
                context_length=config.context_length,
                embedding_dim=config.embedding_dim,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                mlp_hidden_dim=config.mlp_hidden_dim,
                activation=config.activation,
                dropout=config.dropout,
                bias=config.bias,
                tie_embeddings=config.weight_tying,
                layer_norm_eps=config.layer_norm_eps,
                device=config.device,
                dtype=config.dtype,
            )
        else:
            raise InvalidGPTConfigError(f"Unsupported config type: {type(config)}")

        # Linear projection from d_model to vocab_size without bias (GPT-2 style)
        self.lm_head = nn.Linear(
            self.config.embedding_dim,
            self.config.vocab_size,
            bias=False,
        )

        # Default GPT-2 normal weight initialization (mean=0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    @property
    def weight(self) -> nn.Parameter:
        """Expose projection weight matrix for weight tying verification."""
        return self.lm_head.weight

    @weight.setter
    def weight(self, new_weight: nn.Parameter) -> None:
        """Set tied weight matrix."""
        self.lm_head.weight = new_weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass projecting hidden activations into vocabulary logits.
        
        Args:
            x: Hidden activation tensor of shape (batch_size, sequence_length, embedding_dim).
            
        Returns:
            Unnormalized vocabulary logit tensor of shape (batch_size, sequence_length, vocab_size).
        """
        if not isinstance(x, torch.Tensor):
            raise InvalidGPTConfigError("Input x must be a PyTorch torch.Tensor")

        if x.dim() < 2:
            raise InvalidGPTConfigError(
                f"Input tensor x must have at least 2 dimensions (batch_size, embedding_dim), got shape {tuple(x.shape)}"
            )

        if x.shape[-1] != self.config.embedding_dim:
            raise InvalidGPTConfigError(
                f"Input tensor final dimension ({x.shape[-1]}) does not match configured embedding_dim ({self.config.embedding_dim})"
            )

        # Project: (B, L, d_model) -> (B, L, vocab_size)
        return self.lm_head(x)
