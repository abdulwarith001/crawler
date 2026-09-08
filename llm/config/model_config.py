"""
ModelConfig module defining central GPT model architecture configuration, serialization, and parameter estimation.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
from .exceptions import InvalidModelConfigError, SerializationError


@dataclass
class ModelConfig:
    """
    Central Configuration blueprint for custom GPT-style Language Models.
    
    Acts as the single source of truth for:
    - Token Embedding & Positional Embedding layers
    - Multi-Head Causal Self-Attention heads
    - FeedForward MLP blocks & Transformer Layers
    - Output LM Head & Weight Tying
    
    Attributes:
        vocab_size: Vocabulary size (e.g. 32000, 65536).
        context_length: Transformer context sequence length L (e.g. 512, 1024, 2048, 4096).
        embedding_dim: Hidden dimension size d_model (e.g. 768, 2560).
        num_layers: Number of transformer blocks (e.g. 12, 32).
        num_heads: Number of parallel attention query heads (e.g. 12, 32).
        num_kv_heads: Number of Key/Value heads for Grouped-Query Attention (default: None -> equal to num_heads).
        mlp_hidden_dim: Hidden dimension of FeedForward MLP (default: 4 * embedding_dim, or ~8/3 * embedding_dim for SwiGLU).
        dropout: Dropout probability float between 0.0 and 1.0 (default: 0.1).
        activation: Non-linear activation function name ('gelu', 'silu', 'relu', 'swiglu') (default: 'gelu').
        bias: Whether to include bias terms in Linear & LayerNorm layers (default: True).
        layer_norm_eps: Epsilon threshold for numerical stability in LayerNorm/RMSNorm (default: 1e-5).
        norm_type: Normalization layer type ('layernorm', 'rmsnorm') (default: 'layernorm').
        initializer_range: Standard deviation range for normal weight initialization (default: 0.02).
        tie_embeddings: Whether to tie token embedding weights with output LM head (default: True).
        rotary_embeddings: Flag enabling Rotary Position Embeddings (RoPE) (default: False).
        rope_theta: Base frequency for RoPE (default: 1,000,000.0).
        flash_attention: Flag enabling PyTorch Scaled Dot Product / FlashAttention (default: True).
        gradient_checkpointing: Flag enabling gradient checkpointing for VRAM savings (default: False).
        use_moe: Flag enabling Sparse Mixture-of-Experts (default: False).
        num_experts: Total number of experts N (default: 8).
        top_k_experts: Active experts routed per token k (default: 2).
        moe_capacity_factor: Expert capacity scale factor (default: 1.25).
        moe_aux_loss_coef: Auxiliary load balancing loss coefficient (default: 0.01).
        moe_router_z_loss_coef: Router z-loss coefficient for numerical stability (default: 0.001).
        moe_router_jitter: Multiplicative router jitter magnitude (default: 0.0).
        moe_every_n_layers: Interval for placing MoE layers (default: 2 -> every other layer).
        moe_layers: Optional explicit list of 0-indexed layers to use MoE (default: None).
        device: Hardware device target ('auto', 'cuda', 'mps', 'cpu') (default: 'auto').
        dtype: Data type string ('float32', 'float16', 'bfloat16') (default: 'float32').
        seed: Random seed integer (default: 42).
    """
    vocab_size: int = 32000
    context_length: int = 512
    embedding_dim: int = 768
    num_layers: int = 12
    num_heads: int = 12
    num_kv_heads: Optional[int] = None
    mlp_hidden_dim: Optional[int] = None
    dropout: float = 0.1
    activation: str = "gelu"
    bias: bool = True
    layer_norm_eps: float = 1e-5
    norm_type: str = "layernorm"
    initializer_range: float = 0.02
    tie_embeddings: bool = True
    rotary_embeddings: bool = False
    rope_theta: float = 1000000.0
    flash_attention: bool = True
    gradient_checkpointing: bool = False
    use_moe: bool = False
    num_experts: int = 8
    top_k_experts: int = 2
    moe_capacity_factor: float = 1.25
    moe_aux_loss_coef: float = 0.01
    moe_router_z_loss_coef: float = 0.001
    moe_router_jitter: float = 0.0
    moe_every_n_layers: int = 2
    moe_layers: Optional[List[int]] = None
    device: str = "auto"
    dtype: str = "float32"
    seed: int = 42

    def __post_init__(self) -> None:
        """Validate architectural parameters and calculate derived attributes."""
        if self.vocab_size <= 0:
            raise InvalidModelConfigError(f"vocab_size must be > 0, got {self.vocab_size}")
        if self.context_length <= 0:
            raise InvalidModelConfigError(f"context_length must be > 0, got {self.context_length}")
        if self.embedding_dim <= 0:
            raise InvalidModelConfigError(f"embedding_dim must be > 0, got {self.embedding_dim}")
        if self.num_layers <= 0:
            raise InvalidModelConfigError(f"num_layers must be > 0, got {self.num_layers}")
        if self.num_heads <= 0:
            raise InvalidModelConfigError(f"num_heads must be > 0, got {self.num_heads}")

        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads

        if self.num_kv_heads <= 0:
            raise InvalidModelConfigError(f"num_kv_heads must be > 0, got {self.num_kv_heads}")

        if self.num_heads % self.num_kv_heads != 0:
            raise InvalidModelConfigError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )

        if self.embedding_dim % self.num_heads != 0:
            raise InvalidModelConfigError(
                f"embedding_dim ({self.embedding_dim}) must be divisible by num_heads ({self.num_heads})"
            )

        if not (0.0 <= self.dropout < 1.0):
            raise InvalidModelConfigError(f"dropout must be between 0.0 and 1.0, got {self.dropout}")

        if self.mlp_hidden_dim is None or self.mlp_hidden_dim <= 0:
            if self.activation.lower() in ["swiglu", "swi_glu"]:
                # Standard SwiGLU sizing: ~ 8/3 * d_model aligned to multiple of 256
                hidden_dim = int(2 * (4 * self.embedding_dim) / 3)
                self.mlp_hidden_dim = ((hidden_dim + 255) // 256) * 256
            else:
                self.mlp_hidden_dim = 4 * self.embedding_dim

        if self.use_moe:
            if self.num_experts < 1:
                raise InvalidModelConfigError(f"num_experts must be >= 1, got {self.num_experts}")
            if not (1 <= self.top_k_experts <= self.num_experts):
                raise InvalidModelConfigError(
                    f"top_k_experts must be in [1, num_experts ({self.num_experts})], got {self.top_k_experts}"
                )
            if self.moe_capacity_factor is not None and self.moe_capacity_factor <= 0:
                raise InvalidModelConfigError(
                    f"moe_capacity_factor must be > 0 or None, got {self.moe_capacity_factor}"
                )

    @property
    def head_dim(self) -> int:
        """Return individual attention head dimension size d_k = embedding_dim / num_heads."""
        return self.embedding_dim // self.num_heads

    @property
    def is_gqa(self) -> bool:
        """Return whether Grouped-Query Attention is active."""
        return (self.num_kv_heads or self.num_heads) < self.num_heads

    def is_moe_layer(self, layer_idx: int) -> bool:
        """
        Return whether the given 0-indexed transformer layer should use MoE.
        """
        if not self.use_moe:
            return False
        if self.moe_layers is not None:
            return layer_idx in self.moe_layers
        if self.moe_every_n_layers > 0:
            return (layer_idx % self.moe_every_n_layers) == 0
        return True


    def estimate_parameters(self) -> Dict[str, int]:
        """
        Estimate exact neural network parameters count.
        
        Returns:
            Dictionary with breakdown of embeddings, transformer layers, LM head, and total params.
        """
        d = self.embedding_dim
        v = self.vocab_size
        l = self.context_length
        mlp = self.mlp_hidden_dim or (4 * d)
        b = 1 if self.bias else 0
        h_q = self.num_heads
        h_kv = self.num_kv_heads or self.num_heads
        d_k = self.head_dim
        d_kv = h_kv * d_k

        # 1. Embeddings: Token embeddings (V * d) + Positional embeddings (L * d if not RoPE)
        token_emb = v * d
        pos_emb = 0 if self.rotary_embeddings else (l * d)
        embed_params = token_emb + pos_emb

        # 2. Single Transformer Layer:
        # Attn Q: d * (h_q * d_k) + b * (h_q * d_k) = d * d + b * d
        # Attn K: d * d_kv + b * d_kv
        # Attn V: d * d_kv + b * d_kv
        # Attn Out: d * d + b * d
        q_params = d * d + b * d
        k_params = d * d_kv + b * d_kv
        v_params = d * d_kv + b * d_kv
        attn_out_params = d * d + b * d
        attn_params = q_params + k_params + v_params + attn_out_params

        # MLP: SwiGLU has 3 projections (gate, up, down); standard MLP has 2 (fc1, fc2)
        is_swiglu = self.activation.lower() in ["swiglu", "swi_glu"]
        if is_swiglu:
            # Gate (d -> mlp), Up (d -> mlp), Down (mlp -> d)
            mlp_params = 2 * (d * mlp + b * mlp) + (mlp * d + b * d)
        else:
            mlp_params = (d * mlp + b * mlp) + (mlp * d + b * d)

        # Norms: RMSNorm has 1 scale param (d), LayerNorm has scale + bias (2d)
        is_rms = self.norm_type.lower() in ["rmsnorm", "rms_norm"]
        params_per_norm = d if is_rms else (2 * d)
        ln_params = 2 * params_per_norm  # Pre-attention norm + Pre-MLP norm

        layer_params = attn_params + mlp_params + ln_params
        total_layers_params = self.num_layers * layer_params

        # 3. Final LN & LM Head (if untied)
        final_ln_params = params_per_norm
        head_params = 0 if self.tie_embeddings else (d * v + b * v)

        total_params = embed_params + total_layers_params + final_ln_params + head_params

        return {
            "token_embeddings": token_emb,
            "position_embeddings": pos_emb,
            "embeddings_total": embed_params,
            "params_per_layer": layer_params,
            "all_layers_total": total_layers_params,
            "final_layer_norm": final_ln_params,
            "lm_head": head_params,
            "total_parameters": total_params,
        }

    def estimate_vram_mb(self, batch_size: int = 32) -> Dict[str, float]:
        """
        Estimate GPU/MPS VRAM memory requirements in Megabytes.
        """
        params_info = self.estimate_parameters()
        total_params = params_info["total_parameters"]

        # Bytes per parameter: 4 for fp32, 2 for fp16/bf16
        bytes_per_param = 2 if self.dtype in ["float16", "fp16", "bfloat16", "bf16"] else 4

        # 1. Model Weights Memory
        model_vram_mb = round((total_params * bytes_per_param) / (1024 * 1024), 2)

        # 2. Gradient Memory (same dtype)
        grad_vram_mb = model_vram_mb

        # 3. AdamW Optimizer Memory (stores 32-bit float momentum + variance = 8 bytes/param)
        opt_vram_mb = round((total_params * 8) / (1024 * 1024), 2)

        # 4. Activation Memory Estimate
        seq_len = self.context_length
        emb_dim = self.embedding_dim
        num_layers = self.num_layers
        act_elements = batch_size * seq_len * emb_dim * num_layers * 12
        act_vram_mb = round((act_elements * bytes_per_param) / (1024 * 1024), 2)

        total_training_vram_mb = round(model_vram_mb + grad_vram_mb + opt_vram_mb + act_vram_mb, 2)
        inference_vram_mb = round(model_vram_mb + (act_vram_mb / 4), 2)

        return {
            "model_weights_vram_mb": model_vram_mb,
            "gradients_vram_mb": grad_vram_mb,
            "optimizer_vram_mb": opt_vram_mb,
            "activation_vram_mb": act_vram_mb,
            "estimated_training_vram_mb": total_training_vram_mb,
            "estimated_inference_vram_mb": inference_vram_mb,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Convert ModelConfig to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        """Construct ModelConfig from dictionary."""
        return cls(**d)

    def to_json(self, indent: int = 2) -> str:
        """Serialize ModelConfig to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "ModelConfig":
        """Deserialize ModelConfig from JSON string."""
        try:
            d = json.loads(json_str)
            return cls.from_dict(d)
        except Exception as e:
            raise SerializationError(f"Failed to parse ModelConfig JSON: {e}")

    def save(self, file_path: str) -> None:
        """Save ModelConfig to JSON or YAML file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, file_path: str) -> "ModelConfig":
        """Load ModelConfig from file."""
        if not os.path.exists(file_path):
            raise SerializationError(f"ConfigFile not found: '{file_path}'")
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        return cls.from_json(content)
