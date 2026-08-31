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
        num_kv_heads = self.config.num_kv_heads

        # 1. QKV Linear Projection module (supports fused MHA and separate GQA projections)
        self.qkv_proj = QKVProjection(self.config)

        # 2. Scaled Dot-Product Attention engine
        self.attn_engine = ScaledDotProductAttention(dropout=self.config.dropout)

        # 3. Rotary Positional Embeddings (if enabled)
        if self.config.rotary_embeddings:
            from llm.positional_embedding.rotary import RotaryEmbedding, apply_rotary_pos_emb
            self.rotary_emb = RotaryEmbedding(
                dim=self.config.head_dim,
                max_seq_len=self.config.context_length,
                theta=self.config.rope_theta,
            )
            self._apply_rope = apply_rotary_pos_emb
        else:
            self.rotary_emb = None
            self._apply_rope = None

        # 4. Output Linear projection: d_model -> d_model
        self.c_proj = nn.Linear(d_model, d_model, bias=self.config.bias)

        # 5. Residual Dropout layer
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
        """Return number of parallel attention query heads h."""
        return self.config.num_heads

    @property
    def num_kv_heads(self) -> int:
        """Return number of parallel attention key/value heads."""
        return self.config.num_kv_heads

    @property
    def is_gqa(self) -> bool:
        """Return whether Grouped-Query Attention is active."""
        return self.config.is_gqa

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
        Forward pass processing Multi-Head / Grouped-Query Causal Self-Attention.
        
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
        num_kv_heads = self.config.num_kv_heads

        # 1. Linear QKV Projection
        q, k, v = self.qkv_proj(x)

        # 2. Split into 4D multi-head tensors:
        # q -> (B, num_heads, L, d_k), k, v -> (B, num_kv_heads, L, d_k)
        q_heads = HeadSplitter.split(q, num_heads)
        k_heads = HeadSplitter.split(k, num_kv_heads)
        v_heads = HeadSplitter.split(v, num_kv_heads)

        # 3. Apply Rotary Positional Embeddings (RoPE) if enabled
        if self.rotary_emb is not None:
            cos, sin = self.rotary_emb(x, seq_len=seq_len)
            q_heads, k_heads = self._apply_rope(q_heads, k_heads, cos, sin)

        # 4. Handle Grouped-Query Attention (GQA) head alignment
        if num_kv_heads < num_heads:
            repeats = num_heads // num_kv_heads
            k_attn = torch.repeat_interleave(k_heads, repeats=repeats, dim=1)
            v_attn = torch.repeat_interleave(v_heads, repeats=repeats, dim=1)
        else:
            k_attn = k_heads
            v_attn = v_heads

        # 5. Scaled Dot Product Attention / FlashAttention
        if (
            self.config.use_flash_attention
            and hasattr(nn.functional, "scaled_dot_product_attention")
            and not return_attn_weights
        ):
            # PyTorch 2.0 SDPA automatically handles Causal Masking, FlashAttention-2, and MPS/CUDA kernels
            context_heads = nn.functional.scaled_dot_product_attention(
                query=q_heads,
                key=k_attn,
                value=v_attn,
                attn_mask=mask,
                dropout_p=self.config.dropout if self.training else 0.0,
                is_causal=True if mask is None else False,
            )
            attn_weights = None
        else:
            # Standard custom Scaled Dot-Product Attention pipeline with attention matrix inspection
            context_heads, attn_weights = self.attn_engine(
                query=q_heads,
                key=k_attn,
                value=v_attn,
                mask=mask,
                is_causal=True,
            )

        self.last_attn_weights = attn_weights

        # 6. Merge 4D multi-head context vectors back into 3D: (B, h, L, d_k) -> (B, L, d_model)
        context = HeadMerger.merge(context_heads)

        # 7. Output Linear projection and dropout: (B, L, d_model) -> (B, L, d_model)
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
