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
    
    Args:
        name: Preset architecture name ('tiny', 'small', 'base', 'large').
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
    else:
        raise InvalidModelConfigError(
            f"Unknown preset architecture '{name}'. Valid options: 'tiny', 'small', 'base', 'large'."
        )
