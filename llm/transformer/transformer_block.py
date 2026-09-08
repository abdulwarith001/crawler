"""
GPTTransformerBlock module implementing the stackable Pre-LayerNorm GPT Decoder Block.
"""

import math
import os
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn

from llm.attention import CausalSelfAttention
from llm.config.model_config import ModelConfig
from llm.feedforward import GPTFeedForward, MoEFeedForward
from llm.normalization import GPTLayerNorm
from .config import TransformerBlockConfig
from .exceptions import InvalidBlockError
from .residual import ResidualConnection


class GPTTransformerBlock(nn.Module):
    """
    Production GPT Transformer Decoder Block.
    
    Architecture (Pre-LayerNorm GPT-2 / GPT-3 style):
        Input x
        ↓
        ln_1:         GPTLayerNorm(x)
        ↓
        attn:         MultiHeadCausalSelfAttention(ln_1(x))
        ↓
        residual_1:   x = x + attn_out
        ↓
        ln_2:         GPTLayerNorm(x)
        ↓
        mlp:          FeedForward(ln_2(x))
        ↓
        residual_2:   x = x + mlp_out
        ↓
        Output x
    """

    def __init__(
        self,
        config: Union[ModelConfig, TransformerBlockConfig],
        block_idx: int = 0,
        seed: Optional[int] = None,
    ) -> None:
        """
        Initialize GPTTransformerBlock.
        
        Args:
            config: ModelConfig or TransformerBlockConfig instance.
            block_idx: Layer index of this block within N stacked layers.
            seed: Optional seed for reproducible weight initialization.
        """
        super().__init__()

        if isinstance(config, ModelConfig):
            self.model_config = config
            self.config = TransformerBlockConfig.from_model_config(config, block_idx=block_idx)
        elif isinstance(config, TransformerBlockConfig):
            self.config = config
            self.model_config = ModelConfig(
                vocab_size=32000,
                context_length=config.context_length,
                embedding_dim=config.embedding_dim,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                mlp_hidden_dim=config.mlp_hidden_dim,
                activation=config.activation,
                dropout=config.dropout,
                bias=config.bias,
                layer_norm_eps=config.layer_norm_eps,
                device=config.device,
                dtype=config.dtype,
            )
        else:
            raise InvalidBlockError(f"Unsupported config type: {type(config)}")

        # 1. Pre-Attention Normalization Layer
        self.ln_1 = GPTLayerNorm(self.model_config)

        # 2. Multi-Head Causal Self-Attention Layer
        self.attn = CausalSelfAttention(self.model_config, seed=seed)

        # 3. First Residual Connection
        self.residual_1 = ResidualConnection()

        # 4. Pre-MLP Normalization Layer
        self.ln_2 = GPTLayerNorm(self.model_config)

        # 5. Feed Forward Network (Dense MLP or Sparse MoE) Layer
        is_moe = getattr(self.model_config, "is_moe_layer", lambda idx: False)(block_idx)
        if is_moe:
            self.mlp = MoEFeedForward(self.model_config, seed=seed)
            self.is_moe = True
        else:
            self.mlp = GPTFeedForward(self.model_config, seed=seed)
            self.is_moe = False

        # 6. Second Residual Connection
        self.residual_2 = ResidualConnection()

        # Apply GPT-2 / GPT-3 Residual Projection Weight Scaling: 1 / sqrt(2 * N)
        # Scales residual output projections (attn.c_proj and mlp.c_proj) to stabilize variance growth
        self.apply_residual_projection_scaling()

    def apply_residual_projection_scaling(self) -> None:
        """Scale residual output projection weights by 1 / sqrt(2 * N)."""
        num_layers = self.config.num_layers
        if num_layers > 0:
            scale_factor = 1.0 / math.sqrt(2.0 * num_layers)
            with torch.no_grad():
                self.attn.c_proj.weight.mul_(scale_factor)
                if hasattr(self.mlp, "apply_residual_scaling"):
                    self.mlp.apply_residual_scaling(scale_factor)
                else:
                    self.mlp.c_proj.weight.mul_(scale_factor)

    @property
    def router_metrics(self) -> dict:
        """Return router metrics if this block uses MoE, else empty dict."""
        return getattr(self.mlp, "last_metrics", {})


    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_trace: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        """
        Forward pass through Pre-LayerNorm Transformer Block.
        
        Args:
            x: Input activation tensor of shape (batch_size, sequence_length, embedding_dim).
            mask: Optional 4D attention mask tensor.
            return_trace: Whether to return a dictionary tracing all intermediate tensor shapes.
            
        Returns:
            Output activation tensor of shape (batch_size, sequence_length, embedding_dim)
            (or tuple of (output, trace_dict) if return_trace=True).
        """
        if not isinstance(x, torch.Tensor):
            raise InvalidBlockError("Input x must be a PyTorch torch.Tensor")

        if x.dim() != 3:
            raise InvalidBlockError(
                f"Input tensor x must be 3D of shape (batch_size, sequence_length, embedding_dim), got shape {tuple(x.shape)}"
            )

        if x.shape[-1] != self.config.embedding_dim:
            raise InvalidBlockError(
                f"Input tensor final dimension ({x.shape[-1]}) does not match configured embedding_dim ({self.config.embedding_dim})"
            )

        trace = {}
        if return_trace:
            trace["input_shape"] = tuple(x.shape)

        # Sublayer 1: Pre-LN Causal Self-Attention + Residual
        norm_1_out = self.ln_1(x)
        if return_trace:
            trace["ln_1_shape"] = tuple(norm_1_out.shape)

        attn_out = self.attn(norm_1_out, mask=mask)
        if return_trace:
            trace["attn_shape"] = tuple(attn_out.shape)

        x = self.residual_1(x, attn_out)
        if return_trace:
            trace["residual_1_shape"] = tuple(x.shape)

        # Sublayer 2: Pre-LN Feed Forward Network + Residual
        norm_2_out = self.ln_2(x)
        if return_trace:
            trace["ln_2_shape"] = tuple(norm_2_out.shape)

        mlp_out = self.mlp(norm_2_out)
        if return_trace:
            trace["mlp_shape"] = tuple(mlp_out.shape)

        x = self.residual_2(x, mlp_out)
        if return_trace:
            trace["output_shape"] = tuple(x.shape)

        if return_trace:
            return x, trace
        return x

    def save_weights(self, file_path: str) -> None:
        """Save transformer block state_dict weights to file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        torch.save(self.state_dict(), file_path)

    def load_weights(self, file_path: str) -> None:
        """Load transformer block state_dict weights from file."""
        state_dict = torch.load(file_path, weights_only=True)
        self.load_state_dict(state_dict)
