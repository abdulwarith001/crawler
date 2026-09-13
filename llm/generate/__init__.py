"""
Core Autoregressive Text Generation & Sampling Primitives for Nylon.
"""

from .sampler import generate_stream, generate_completion, SamplerConfig

__all__ = [
    "generate_stream",
    "generate_completion",
    "SamplerConfig",
]
