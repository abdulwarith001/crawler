"""
LearnedPositionalEmbedding module generating learned position vectors for sequence locations.
"""

import os
from typing import Optional, Union
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from .config import PositionalEmbeddingConfig
from .exceptions import PositionalDimensionError
from .initializer import PositionalInitializer
from .validator import validate_position_ids


class LearnedPositionalEmbedding(nn.Module):
    """
    GPT-2 Style Learned Positional Embedding module.
    
    Responsibilities:
    - Wraps torch.nn.Embedding table for C-level O(1) memory lookup of position indices [0, 1, ..., L-1].
    - Generates 3D continuous position embeddings (B, L, d_model) matching token embedding shapes.
    - Supports configurable weight initialization (Normal, Uniform, Xavier, Kaiming).
    - Enforces out-of-bounds position ID validation.
    
    Shape Transformations:
        Input Position IDs: (batch_size, sequence_length) e.g., torch.Size([32, 512])
        Output Embeddings:  (batch_size, sequence_length, d) e.g., torch.Size([32, 512, 768])
    """

    def __init__(
        self,
        config: Union[ModelConfig, PositionalEmbeddingConfig],
        init_scheme: str = "normal",
        seed: Optional[int] = None,
    ) -> None:
        """
        Initialize LearnedPositionalEmbedding module.
        
        Args:
            config: ModelConfig or PositionalEmbeddingConfig instance.
            init_scheme: Initialization scheme ('normal', 'uniform', 'xavier_uniform', etc.).
            seed: Optional random seed for reproducible weight initialization.
        """
        super().__init__()

        if isinstance(config, ModelConfig):
            self.config = PositionalEmbeddingConfig.from_model_config(config)
        elif isinstance(config, PositionalEmbeddingConfig):
            self.config = config
        else:
            raise PositionalDimensionError(f"Unsupported config type: {type(config)}")

        # 1. Instantiate PyTorch nn.Embedding lookup table for positions [0, 1, ..., context_length-1]
        self.embedding = nn.Embedding(
            num_embeddings=self.config.context_length,
            embedding_dim=self.config.embedding_dim,
        )

        # 2. Apply requested weight initialization scheme
        PositionalInitializer.initialize(
            weight=self.embedding.weight,
            scheme=init_scheme,
            std=self.config.initializer_range,
            seed=seed,
        )

    @property
    def weight(self) -> nn.Parameter:
        """
        Expose positional embedding weight Parameter matrix.
        
        Shape: (context_length, embedding_dim)
        """
        return self.embedding.weight

    @property
    def context_length(self) -> int:
        """Return maximum context sequence length L."""
        return self.config.context_length

    @property
    def embedding_dim(self) -> int:
        """Return embedding dimension d_model."""
        return self.config.embedding_dim

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass looking up positional vector embeddings for position IDs.
        
        Args:
            position_ids: 2D integer tensor of shape (batch_size, sequence_length)
                          or 1D integer tensor of shape (sequence_length,).
            
        Returns:
            3D float tensor of shape (batch_size, sequence_length, embedding_dim).
        """
        if not isinstance(position_ids, torch.Tensor):
            raise PositionalDimensionError("position_ids must be a torch.Tensor")

        if position_ids.dim() not in (1, 2):
            raise PositionalDimensionError(
                f"position_ids must be 1D or 2D tensor, got shape {tuple(position_ids.shape)}"
            )

        # Handle 1D input tensor (sequence_length,) -> expand to (1, sequence_length)
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)

        # Validate position ID bounds against context_length
        validate_position_ids(position_ids, self.config.context_length)

        # Lookup embeddings: (B, L) -> (B, L, d_model)
        return self.embedding(position_ids)

    def save_weights(self, file_path: str) -> None:
        """Save positional embedding state_dict weights to file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        torch.save(self.state_dict(), file_path)

    def load_weights(self, file_path: str) -> None:
        """Load positional embedding state_dict weights from file."""
        state_dict = torch.load(file_path, weights_only=True)
        self.load_state_dict(state_dict)
