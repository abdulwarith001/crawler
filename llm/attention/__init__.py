"""
LLM Multi-Head Causal Self-Attention Package Initializer.
"""

from .causal_mask import CausalMask
from .config import AttentionConfig
from .exceptions import AttentionError, HeadDimensionError, InvalidAttentionError
from .head_merger import HeadMerger
from .head_splitter import HeadSplitter
from .multi_head_attention import CausalSelfAttention
from .projections import QKVProjection
from .scaled_dot_product import ScaledDotProductAttention
from .statistics import AttentionStatistics
from .validator import validate_attention_input

__all__ = [
    "AttentionConfig",
    "CausalSelfAttention",
    "QKVProjection",
    "HeadSplitter",
    "CausalMask",
    "ScaledDotProductAttention",
    "HeadMerger",
    "AttentionStatistics",
    "validate_attention_input",
    "AttentionError",
    "InvalidAttentionError",
    "HeadDimensionError",
]
