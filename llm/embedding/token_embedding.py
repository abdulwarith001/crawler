"""
TokenEmbedding module converting discrete integer token IDs into dense vector representations.
"""

import os
from typing import Optional, Union
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from .config import EmbeddingConfig
from .embedding_initializer import EmbeddingInitializer
from .embedding_utils import validate_token_ids
from .exceptions import EmbeddingDimensionError, InvalidTokenIDError


class TokenEmbedding(nn.Module):
    """
    Production Token Embedding module for custom GPT models.
    
    Responsibilities:
    - Wraps torch.nn.Embedding table for C-level O(1) memory lookup.
    - Transforms 2D discrete integer token sequences (B, L) into 3D dense continuous vector representations (B, L, d_model).
    - Exposes weight property for weight tying with output LM Head.
    - Supports configurable weight initialization (Normal, Uniform, Xavier, Kaiming).
    - Enforces out-of-bounds token ID validation.
    
    Shape Transformations:
        Input:  (batch_size, context_length)        e.g., torch.Size([32, 512])
        Output: (batch_size, context_length, d)      e.g., torch.Size([32, 512, 768])
    """

    def __init__(
        self,
        config: Union[ModelConfig, EmbeddingConfig],
        init_scheme: str = "normal",
        seed: Optional[int] = None,
    ) -> None:
        """
        Initialize TokenEmbedding module.
        
        Args:
            config: ModelConfig or EmbeddingConfig instance.
            init_scheme: Initialization scheme ('normal', 'uniform', 'xavier_uniform', etc.).
            seed: Optional random seed for reproducible weight initialization.
        """
        super().__init__()

        if isinstance(config, ModelConfig):
            self.config = EmbeddingConfig.from_model_config(config)
        elif isinstance(config, EmbeddingConfig):
            self.config = config
        else:
            raise EmbeddingDimensionError(f"Unsupported config type: {type(config)}")

        # 1. Instantiate PyTorch nn.Embedding lookup table
        self.embedding = nn.Embedding(
            num_embeddings=self.config.vocab_size,
            embedding_dim=self.config.embedding_dim,
        )

        # 2. Apply requested weight initialization scheme
        EmbeddingInitializer.initialize(
            weight=self.embedding.weight,
            scheme=init_scheme,
            std=self.config.initializer_range,
            seed=seed,
        )

    @property
    def weight(self) -> nn.Parameter:
        """
        Expose embedding weight Parameter matrix for weight tying (tie_embeddings=True).
        
        Shape: (vocab_size, embedding_dim)
        """
        return self.embedding.weight

    @property
    def vocab_size(self) -> int:
        """Return vocabulary size."""
        return self.config.vocab_size

    @property
    def embedding_dim(self) -> int:
        """Return embedding dimension d_model."""
        return self.config.embedding_dim

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass looking up dense vector embeddings for input token IDs.
        
        Args:
            input_ids: 2D integer tensor of shape (batch_size, sequence_length).
            
        Returns:
            3D float tensor of shape (batch_size, sequence_length, embedding_dim).
        """
        if not isinstance(input_ids, torch.Tensor):
            raise EmbeddingDimensionError("input_ids must be a torch.Tensor")

        if input_ids.dim() != 2:
            raise EmbeddingDimensionError(
                f"input_ids must be 2D tensor of shape (batch_size, sequence_length), got shape {tuple(input_ids.shape)}"
            )

        # Validate token ID bounds against vocab_size
        validate_token_ids(input_ids, self.config.vocab_size)

        # Lookup embeddings: (B, L) -> (B, L, d_model)
        return self.embedding(input_ids)

    def save_weights(self, file_path: str) -> None:
        """Save embedding state_dict weights to file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        torch.save(self.state_dict(), file_path)

    def load_weights(self, file_path: str) -> None:
        """Load embedding state_dict weights from file."""
        state_dict = torch.load(file_path, weights_only=True)
        self.load_state_dict(state_dict)
