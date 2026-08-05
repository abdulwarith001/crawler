"""
Multi-Head Causal Self-Attention module for auto-regressive Transformer models.
"""

import os
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from .causal_mask import CausalMask
from .config import AttentionConfig
from .exceptions import InvalidAttentionError
from .head_merger import HeadMerger
from .head_splitter import HeadSplitter
from .projections import QKVProjection
from .scaled_dot_product import ScaledDotProductAttention


class CausalSelfAttention(nn.Module):
    """
    Production Multi-Head Causal Self-Attention module for custom GPT models.
    
    Pipeline:
        Input:  (batch_size, context_length, d_model)
        ↓
        QKVProjection: Q, K, V each of shape (B, L, d_model)
        ↓
        HeadSplitter: Q, K, V each reshaped to (B, h, L, d_k)
        ↓
        ScaledDotProductAttention (or PyTorch 2.0 FlashAttention SDPA):
        Attention Scores = softmax( (Q @ K^T) / sqrt(d_k) + CausalMask ) @ V -> (B, h, L, d_k)
        ↓
        HeadMerger: Reshaped back to (B, L, d_model)
        ↓
        OutputProjection: Linear(d_model -> d_model) + Dropout
        ↓
        Output: (batch_size, context_length, d_model)
    """

    def __init__(
        self,
        config: Union[ModelConfig, AttentionConfig],
        init_scheme: str = "normal",
        seed: Optional[int] = None,
    ) -> None:
        """
        Initialize CausalSelfAttention module.
        
        Args:
            config: ModelConfig or AttentionConfig instance.
            init_scheme: Weight initialization scheme ('normal', 'uniform', 'xavier_uniform', etc.).
            seed: Optional seed for reproducible weight initialization.
        """
        super().__init__()

        if isinstance(config, ModelConfig):
            self.config = AttentionConfig.from_model_config(config)
        elif isinstance(config, AttentionConfig):
            self.config = config
        else:
            raise InvalidAttentionError(f"Unsupported config type: {type(config)}")

        d_model = self.config.embedding_dim
        num_heads = self.config.num_heads

        # 1. QKV Linear Projection module
        self.qkv_proj = QKVProjection(self.config)

        # 2. Scaled Dot-Product Attention engine
        self.attn_engine = ScaledDotProductAttention(dropout=self.config.dropout)

        # 3. Output Linear projection: d_model -> d_model
        self.c_proj = nn.Linear(d_model, d_model, bias=self.config.bias)

        # 4. Residual Dropout layer
        self.resid_dropout = nn.Dropout(p=self.config.dropout)

        # Storage for last attention weights for inspection & visualization
        self.last_attn_weights: Optional[torch.Tensor] = None

        # Apply GPT-2 normal weight initialization (mean=0, std=0.02)
        if seed is not None:
            torch.manual_seed(seed)

        with torch.no_grad():
            nn.init.normal_(self.c_proj.weight, mean=0.0, std=0.02)
            if self.c_proj.bias is not None:
                nn.init.zeros_(self.c_proj.bias)

    @property
    def num_heads(self) -> int:
        """Return number of parallel attention heads h."""
        return self.config.num_heads

    @property
    def head_dim(self) -> int:
        """Return head dimension d_k."""
        return self.config.head_dim

    @property
    def embedding_dim(self) -> int:
        """Return embedding dimension d_model."""
        return self.config.embedding_dim

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attn_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass processing Multi-Head Causal Self-Attention.
        
        Args:
            x: Input activation tensor of shape (batch_size, sequence_length, embedding_dim).
            mask: Optional 4D mask tensor.
            return_attn_weights: Whether to return tuple (output, attn_weights).
            
        Returns:
            Output tensor of shape (batch_size, sequence_length, embedding_dim)
            (or tuple of (output, attn_weights) if return_attn_weights=True).
        """
        if not isinstance(x, torch.Tensor):
            raise InvalidAttentionError("Input x must be a PyTorch torch.Tensor")

        if x.dim() != 3:
            raise InvalidAttentionError(
                f"Input tensor x must be 3D of shape (batch_size, sequence_length, embedding_dim), got shape {tuple(x.shape)}"
            )

        if x.shape[-1] != self.config.embedding_dim:
            raise InvalidAttentionError(
                f"Input tensor final dimension ({x.shape[-1]}) does not match configured embedding_dim ({self.config.embedding_dim})"
            )

        batch_size, seq_len, _ = x.shape
        num_heads = self.config.num_heads

        # 1. Linear QKV Projection: (B, L, d_model) -> Q, K, V each of shape (B, L, d_model)
        q, k, v = self.qkv_proj(x)

        # 2. Split into 4D multi-head tensors: (B, L, d_model) -> (B, h, L, d_k)
        q_heads = HeadSplitter.split(q, num_heads)
        k_heads = HeadSplitter.split(k, num_heads)
        v_heads = HeadSplitter.split(v, num_heads)

        # 3. Fast-path: PyTorch 2.0 Scaled Dot Product Attention / FlashAttention
        # Checks if PyTorch SDPA is available and user enabled use_flash_attention without returning weights
        if (
            self.config.use_flash_attention
            and hasattr(nn.functional, "scaled_dot_product_attention")
            and not return_attn_weights
        ):
            # PyTorch 2.0 SDPA automatically handles Causal Masking, FlashAttention-2, and MPS/CUDA kernels!
            context_heads = nn.functional.scaled_dot_product_attention(
                query=q_heads,
                key=k_heads,
                value=v_heads,
                attn_mask=mask,
                dropout_p=self.config.dropout if self.training else 0.0,
                is_causal=True if mask is None else False,
            )
            attn_weights = None
        else:
            # Standard custom Scaled Dot-Product Attention pipeline with attention matrix inspection
            context_heads, attn_weights = self.attn_engine(
                query=q_heads,
                key=k_heads,
                value=v_heads,
                mask=mask,
                is_causal=True,
            )

        self.last_attn_weights = attn_weights

        # 4. Merge 4D multi-head context vectors back into 3D: (B, h, L, d_k) -> (B, L, d_model)
        context = HeadMerger.merge(context_heads)

        # 5. Output Linear projection and dropout: (B, L, d_model) -> (B, L, d_model)
        output = self.resid_dropout(self.c_proj(context))

        if return_attn_weights:
            return output, attn_weights
        return output

    def save_weights(self, file_path: str) -> None:
        """Save attention state_dict weights to file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        torch.save(self.state_dict(), file_path)

    def load_weights(self, file_path: str) -> None:
        """Load attention state_dict weights from file."""
        state_dict = torch.load(file_path, weights_only=True)
        self.load_state_dict(state_dict)
