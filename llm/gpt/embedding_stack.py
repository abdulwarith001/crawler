"""
EmbeddingStack module combining Token Embeddings and Learned Positional Embeddings.
"""

import math
from typing import Optional, Union
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from llm.embedding.token_embedding import TokenEmbedding
from llm.positional_embedding.position_generator import PositionGenerator
from llm.positional_embedding.positional_embedding import LearnedPositionalEmbedding
from .config import GPTConfig
from .exceptions import InvalidGPTConfigError


class EmbeddingStack(nn.Module):
    """
    Input Embedding Stack combining semantic token embeddings and positional location vectors.
    
    Pipeline:
        input_ids (B, L)
        ↓
        TokenEmbedding: tok_emb (B, L, d_model)
        ↓
        LearnedPositionalEmbedding: pos_emb (B, L, d_model)
        ↓
        Element-wise Sum: (tok_emb + pos_emb)
        ↓
        Dropout: Dropout(p=dropout)
        ↓
        Output: (B, L, d_model)
    """

    def __init__(self, config: Union[ModelConfig, GPTConfig]) -> None:
        """
        Initialize EmbeddingStack module.
        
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

        # 1. Token Embedding module
        self.tok_emb = TokenEmbedding(self.model_config)

        # 2. Learned Positional Embedding module (only needed if RoPE is not enabled)
        self.use_rotary = getattr(self.model_config, "rotary_embeddings", False)
        if not self.use_rotary:
            self.pos_emb = LearnedPositionalEmbedding(self.model_config)
        else:
            self.pos_emb = None

        # 3. Embedding Dropout layer
        self.dropout = nn.Dropout(p=self.config.dropout)

    @property
    def token_embedding(self) -> TokenEmbedding:
        """Expose TokenEmbedding sub-module."""
        return self.tok_emb

    @property
    def positional_embedding(self) -> Union[LearnedPositionalEmbedding, None]:
        """Expose LearnedPositionalEmbedding sub-module."""
        return self.pos_emb

    @property
    def weight(self) -> nn.Parameter:
        """Expose Token Embedding weight matrix for weight tying."""
        return self.tok_emb.weight

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass converting discrete token IDs or continuous embeddings to activation vectors.
        
        Args:
            input_ids: Optional 2D integer tensor of shape (batch_size, sequence_length).
            inputs_embeds: Optional 3D float tensor of shape (batch_size, sequence_length, embedding_dim).
            
        Returns:
            3D dense float tensor of shape (batch_size, sequence_length, embedding_dim).
        """
        if inputs_embeds is not None:
            if not isinstance(inputs_embeds, torch.Tensor):
                raise InvalidGPTConfigError("Input inputs_embeds must be a PyTorch torch.Tensor")
            if inputs_embeds.dim() != 3:
                raise InvalidGPTConfigError(
                    f"Input inputs_embeds must be a 3D tensor (batch_size, sequence_length, embedding_dim), got shape {tuple(inputs_embeds.shape)}"
                )
            if inputs_embeds.shape[-1] != self.config.embedding_dim:
                raise InvalidGPTConfigError(
                    f"inputs_embeds embedding_dim ({inputs_embeds.shape[-1]}) does not match model embedding_dim ({self.config.embedding_dim})"
                )
            tok_embeddings = inputs_embeds
            batch_size, seq_len, _ = inputs_embeds.shape
        else:
            if input_ids is None or not isinstance(input_ids, torch.Tensor):
                raise InvalidGPTConfigError("Either input_ids or inputs_embeds must be provided as a PyTorch torch.Tensor")
            if input_ids.dim() != 2:
                raise InvalidGPTConfigError(
                    f"Input input_ids must be a 2D tensor (batch_size, sequence_length), got shape {tuple(input_ids.shape)}"
                )
            batch_size, seq_len = input_ids.shape
            # 1. Lookup semantic token embeddings: (B, L) -> (B, L, d_model)
            tok_embeddings = self.tok_emb(input_ids)

        # NEFTune: Noisy Embedding Fine-Tuning (ICLR 2024 Spotlight)
        # Applied exclusively during training to prevent sequence memorization
        neftune_alpha = getattr(self.model_config, "neftune_alpha", 0.0)
        if self.training and neftune_alpha > 0.0:
            scale = neftune_alpha / math.sqrt(seq_len * self.config.embedding_dim)
            noise = torch.empty_like(tok_embeddings).uniform_(-1.0, 1.0) * scale
            tok_embeddings = tok_embeddings + noise

        if self.use_rotary or self.pos_emb is None:
            # RoPE handles relative positional encodings in the attention blocks
            return self.dropout(tok_embeddings)

        # 2. Generate matching 2D position IDs [0, 1, ..., L-1]: (B, L)
        position_ids = torch.arange(seq_len, dtype=torch.long, device=tok_embeddings.device).unsqueeze(0).expand(batch_size, -1)

        # 3. Lookup learned positional embeddings: (B, L) -> (B, L, d_model)
        pos_embeddings = self.pos_emb(position_ids)

        # 4. Element-wise addition + Dropout: (B, L, d_model)
        return self.dropout(tok_embeddings + pos_embeddings)
