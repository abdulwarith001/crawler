"""
Configuration definitions for the Tokenizer Engine.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class NormalizerConfig:
    """
    Configuration options for TextNormalizer.
    
    Attributes:
        unicode_normal_form: Standard Unicode normalization form ('NFKC', 'NFC', 'NFD', 'NFKD', or None).
        lowercase: Whether to convert text to lowercase.
        normalize_whitespace: Whether to standardize whitespaces (collapsing redundant spaces).
        normalize_quotes: Whether to replace smart/curly quotes with ASCII equivalents.
        normalize_punctuation: Whether to standardize hyphens, dashes, and ellipsis.
        preserve_indentation: Whether line leading whitespace (code indentation) should be preserved.
    """
    unicode_normal_form: Optional[str] = "NFKC"
    lowercase: bool = False
    normalize_whitespace: bool = True
    normalize_quotes: bool = True
    normalize_punctuation: bool = True
    preserve_indentation: bool = True


@dataclass
class TokenizerConfig:
    """
    General Tokenizer training and execution configuration.
    """
    vocab_size: int = 32000
    special_tokens: List[str] = field(
        default_factory=lambda: ["<pad>", "<unk>", "<bos>", "<eos>", "<mask animate>".replace(" animate", "")]
    )
    normalizer_config: NormalizerConfig = field(default_factory=NormalizerConfig)
