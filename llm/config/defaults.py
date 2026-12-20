"""
Preset model architectures (TinyGPT, SmallGPT, BaseGPT, LargeGPT).
"""

from typing import Dict
from .exceptions import InvalidModelConfigError
from .model_config import ModelConfig


def get_preset(name: str = "small", vocab_size: int = 32000, context_length: int = 512) -> ModelConfig:
    """
    Get a predefined ModelConfig architecture preset.
    
    Presets:
    - 'tiny': 6 layers, 6 heads, 384 embed dim (~15M params). Ideal for quick debugging & testing.
    - 'small': 12 layers, 12 heads, 768 embed dim (~124M params). Standard nanoGPT / GPT-2 Small.
    - 'base': 24 layers, 16 heads, 1024 embed dim (~350M params). Standard GPT-2 Medium.
    - 'large': 36 layers, 20 heads, 1280 embed dim (~774M params). Standard GPT-2 Large.
    - '500m': 24 layers, 16 heads, 4 kv heads, 1024 embed dim, SwiGLU, RMSNorm, RoPE (~450M params).
    - '1b': 24 layers, 16 heads, 4 kv heads, 2048 embed dim, SwiGLU, RMSNorm, RoPE (~1.35B total / ~1.08B non-embed params).
    - '3b': 32 layers, 32 heads, 8 kv heads, 2560 embed dim, SwiGLU, RMSNorm, RoPE (~3.0B params).
    
    Args:
        name: Preset architecture name ('tiny', 'small', 'base', 'large', '500m', '1b', '3b').
        vocab_size: Vocabulary size (default: 32000).
        context_length: Context sequence length (default: 512).
        
    Returns:
        ModelConfig instance.
    """
    name_lower = name.lower()

    if name_lower == "tiny":
        return ModelConfig(
            vocab_size=vocab_size,
            context_length=context_length,
            embedding_dim=384,
            num_layers=6,
            num_heads=6,
            mlp_hidden_dim=1536,
        )
    elif name_lower == "small":
        return ModelConfig(
            vocab_size=vocab_size,
            context_length=context_length,
            embedding_dim=768,
            num_layers=12,
            num_heads=12,
            mlp_hidden_dim=3072,
        )
    elif name_lower == "base" or name_lower == "medium":
        return ModelConfig(
            vocab_size=vocab_size,
            context_length=context_length,
            embedding_dim=1024,
            num_layers=24,
            num_heads=16,
            mlp_hidden_dim=4096,
        )
    elif name_lower == "large":
        return ModelConfig(
            vocab_size=vocab_size,
            context_length=context_length,
            embedding_dim=1280,
            num_layers=36,
            num_heads=20,
            mlp_hidden_dim=5120,
        )
    elif name_lower in ["500m", "500m_modern"]:
        ctx = context_length if context_length != 512 else 2048
        return ModelConfig(
            vocab_size=vocab_size,
            context_length=ctx,
            embedding_dim=1024,
            num_layers=24,
            num_heads=16,
            num_kv_heads=4,
            mlp_hidden_dim=3584,
            activation="swiglu",
            norm_type="rmsnorm",
            rotary_embeddings=True,
            rope_theta=1000000.0,
            bias=False,
            tie_embeddings=False,
        )
    elif name_lower in ["1b", "1b_modern"]:
        ctx = context_length if context_length != 512 else 4096
        vocab = vocab_size if vocab_size != 32000 else 65536
        return ModelConfig(
            vocab_size=vocab,
            context_length=ctx,
            embedding_dim=2048,
            num_layers=24,
            num_heads=16,
            num_kv_heads=4,
            mlp_hidden_dim=5632,
            dropout=0.0,
            activation="swiglu",
            norm_type="rmsnorm",
            rotary_embeddings=True,
            rope_theta=1000000.0,
            bias=False,
            tie_embeddings=False,
        )
    elif name_lower in ["3b", "3b_modern"]:
        ctx = context_length if context_length != 512 else 4096
        vocab = vocab_size if vocab_size != 32000 else 65536
        return ModelConfig(
            vocab_size=vocab,
            context_length=ctx,
            embedding_dim=2560,
            num_layers=36,
            num_heads=32,
            num_kv_heads=8,
            mlp_hidden_dim=7680,
            activation="swiglu",
            norm_type="rmsnorm",
            rotary_embeddings=True,
            rope_theta=1000000.0,
            bias=False,
            tie_embeddings=False,
        )
    elif name_lower in ["5b", "5b_modern"]:
        ctx = context_length if context_length != 512 else 4096
        vocab = vocab_size if vocab_size != 32000 else 65536
        return ModelConfig(
            vocab_size=vocab,
            context_length=ctx,
            embedding_dim=3584,
            num_layers=32,
            num_heads=28,
            num_kv_heads=4,
            mlp_hidden_dim=10240,
            activation="swiglu",
            norm_type="rmsnorm",
            rotary_embeddings=True,
            rope_theta=1000000.0,
            bias=False,
            tie_embeddings=False,
        )
    else:
        raise InvalidModelConfigError(
            f"Unknown preset architecture '{name}'. Valid options: 'tiny', 'small', 'base', 'large', '500m', '1b', '3b', '5b'."
        )
