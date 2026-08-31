"""
QKVProjection module performing linear projections for Query, Key, and Value matrices.
"""

from typing import Tuple, Union
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from .config import AttentionConfig
from .exceptions import InvalidAttentionError


class QKVProjection(nn.Module):
    """
    Query, Key, and Value (QKV) Linear Projection module for Multi-Head Self-Attention.
    
    Supports two architectural modes:
    1. Fused QKV Projection (GPT-2 / nanoGPT style): Single Linear(d_model -> 3 * d_model) for maximum BLAS/GEMM GPU throughput.
    2. Separate Projections (PyTorch standard style): Three independent Linear(d_model -> d_model) layers.
    
    Shape Transformations:
        Input:  (batch_size, context_length, d_model)
        Output: Tuple of (Query, Key, Value), each of shape (batch_size, context_length, d_model)
    """

    def __init__(self, config: Union[ModelConfig, AttentionConfig]) -> None:
        """
        Initialize QKVProjection module.
        
        Args:
            config: ModelConfig or AttentionConfig instance.
        """
        super().__init__()

        if isinstance(config, ModelConfig):
            self.config = AttentionConfig.from_model_config(config)
        elif isinstance(config, AttentionConfig):
            self.config = config
        else:
            raise InvalidAttentionError(f"Unsupported config type: {type(config)}")

        d_model = self.config.embedding_dim
        bias = self.config.bias
        head_dim = self.config.head_dim
        num_heads = self.config.num_heads
        num_kv_heads = self.config.num_kv_heads

        self.fused = self.config.fused_qkv and (num_kv_heads == num_heads)
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        if self.fused:
            # Single fused projection for standard MHA: d_model -> 3 * d_model
            self.c_attn = nn.Linear(d_model, 3 * d_model, bias=bias)
        else:
            # Separate projections (required for GQA or when fused_qkv=False)
            self.q_proj = nn.Linear(d_model, num_heads * head_dim, bias=bias)
            self.k_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=bias)
            self.v_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=bias)

        # Default GPT-2 Normal Initialization (mean=0, std=0.02)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Apply GPT-2 normal initialization (mean=0, std=0.02, zero bias)."""
        with torch.no_grad():
            if self.fused:
                nn.init.normal_(self.c_attn.weight, mean=0.0, std=0.02)
                if self.c_attn.bias is not None:
                    nn.init.zeros_(self.c_attn.bias)
            else:
                for proj in [self.q_proj, self.k_proj, self.v_proj]:
                    nn.init.normal_(proj.weight, mean=0.0, std=0.02)
                    if proj.bias is not None:
                        nn.init.zeros_(proj.bias)

    @property
    def embedding_dim(self) -> int:
        """Return input/output embedding dimension d_model."""
        return self.config.embedding_dim

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass projecting input activations into Query, Key, and Value tensors.
        
        Args:
            x: Input activation tensor of shape (batch_size, sequence_length, embedding_dim).
            
        Returns:
            Tuple of (query, key, value):
                query: (batch_size, sequence_length, num_heads * head_dim)
                key:   (batch_size, sequence_length, num_kv_heads * head_dim)
                value: (batch_size, sequence_length, num_kv_heads * head_dim)
        """
        if not isinstance(x, torch.Tensor):
            raise InvalidAttentionError("Input x must be a PyTorch torch.Tensor")

        if x.dim() < 2:
            raise InvalidAttentionError(
                f"Input tensor must have at least 2 dimensions (batch_size, embedding_dim), got shape {tuple(x.shape)}"
            )

        if x.shape[-1] != self.config.embedding_dim:
            raise InvalidAttentionError(
                f"Input tensor final dimension ({x.shape[-1]}) does not match configured embedding_dim ({self.config.embedding_dim})"
            )

        if self.fused:
            # 1. Fused GEMM computation: (B, L, d_model) -> (B, L, 3 * d_model)
            qkv = self.c_attn(x)

            # 2. Split along final dimension: 3 * d_model -> (Q, K, V) each of shape (B, L, d_model)
            query, key, value = torch.split(qkv, self.config.embedding_dim, dim=-1)
        else:
            # Separate GEMM computations (supporting asymmetric GQA key/value dimensions)
            query = self.q_proj(x)
            key = self.k_proj(x)
            value = self.v_proj(x)

        return query, key, value
