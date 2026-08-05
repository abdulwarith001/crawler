"""
InputEmbedding module combining Token Embedding and Learned Positional Embedding into the complete Transformer Input Stage.
"""

import os
from typing import Optional, Union
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from llm.embedding.token_embedding import TokenEmbedding
from .config import PositionalEmbeddingConfig
from .position_generator import PositionGenerator
from .positional_embedding import LearnedPositionalEmbedding


class InputEmbedding(nn.Module):
    """
    Complete Input Embedding stage for GPT-style Language Models.
    
    Responsibilities:
    1. Looks up Token Embeddings for input IDs: (B, L) -> (B, L, d_model).
    2. Generates Position IDs [0, 1, ..., L-1] and looks up Positional Embeddings: (B, L) -> (B, L, d_model).
    3. Adds Token and Positional embeddings: x = E_tok + E_pos.
    4. Applies embedding dropout layer: x = Dropout(x).
    
    Public API:
        input_embedding = InputEmbedding(config)
        x = input_embedding(input_ids)
    """

    def __init__(
        self,
        config: Union[ModelConfig, PositionalEmbeddingConfig],
        init_scheme: str = "normal",
        seed: Optional[int] = None,
    ) -> None:
        """
        Initialize InputEmbedding combiner module.
        
        Args:
            config: ModelConfig instance.
            init_scheme: Weight initialization scheme (default: 'normal').
            seed: Optional seed for reproducible initialization.
        """
        super().__init__()

        if isinstance(config, ModelConfig):
            self.model_config = config
            self.pos_config = PositionalEmbeddingConfig.from_model_config(config)
        else:
            self.model_config = None
            self.pos_config = config

        # 1. Token Embedding module
        self.tok_embed = TokenEmbedding(config, init_scheme=init_scheme, seed=seed)

        # 2. Learned Positional Embedding module
        self.pos_embed = LearnedPositionalEmbedding(config)

        # 3. Embedding Dropout layer
        self.dropout = nn.Dropout(p=self.pos_config.dropout)

    @property
    def token_embedding(self) -> TokenEmbedding:
        """Return reference to internal TokenEmbedding module."""
        return self.tok_embed

    @property
    def positional_embedding(self) -> LearnedPositionalEmbedding:
        """Return reference to internal LearnedPositionalEmbedding module."""
        return self.pos_embed

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass producing combined input embedding representations.
        
        Args:
            input_ids: 2D integer tensor of token IDs, shape (batch_size, sequence_length).
            position_ids: Optional 2D integer tensor of position IDs, shape (batch_size, sequence_length).
            
        Returns:
            3D float tensor of combined embeddings, shape (batch_size, sequence_length, embedding_dim).
        """
        # 1. Lookup Token Embeddings: (B, L) -> (B, L, d_model)
        tok_emb = self.tok_embed(input_ids)

        # 2. Auto-generate Position IDs if not explicitly provided
        if position_ids is None:
            position_ids = PositionGenerator.from_tensor(input_ids)

        # 3. Lookup Positional Embeddings: (B, L) -> (B, L, d_model)
        pos_emb = self.pos_embed(position_ids)

        # 4. Element-wise addition: x = E_token + E_position
        x = tok_emb + pos_emb

        # 5. Apply Embedding Dropout: x = Dropout(x)
        return self.dropout(x)

    def save_weights(self, file_path: str) -> None:
        """Save complete input embedding state_dict weights to file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        torch.save(self.state_dict(), file_path)

    def load_weights(self, file_path: str) -> None:
        """Load complete input embedding state_dict weights from file."""
        state_dict = torch.load(file_path, weights_only=True)
        self.load_state_dict(state_dict)
