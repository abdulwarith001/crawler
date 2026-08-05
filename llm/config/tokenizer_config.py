"""
TokenizerConfig module defining tokenizer artifact locations and special token mappings.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional
from .exceptions import InvalidModelConfigError


@dataclass
class TokenizerConfig:
    """
    Configuration blueprint for Tokenizer loading and special token ID mappings.
    
    Attributes:
        tokenizer_path: Directory path to trained tokenizer artifacts (default: 'models/tokenizer').
        vocab_size: Total vocabulary size (default: 32000).
        special_tokens: Mapping dictionary of special token names to integer IDs.
        pad_token_id: Padding token ID (default: 0).
        unk_token_id: Unknown token ID (default: 1).
        bos_token_id: Beginning of sequence token ID (default: 2).
        eos_token_id: End of sequence token ID (default: 3).
        mask_token_id: Mask token ID (default: 4).
    """
    tokenizer_path: str = "models/tokenizer"
    vocab_size: int = 32000
    special_tokens: Dict[str, int] = field(
        default_factory=lambda: {
            "<pad>": 0,
            "<unk>": 1,
            "<bos>": 2,
            "<eos>": 3,
            "<mask>": 4,
        }
    )
    pad_token_id: int = 0
    unk_token_id: int = 1
    bos_token_id: int = 2
    eos_token_id: int = 3
    mask_token_id: int = 4

    def __post_init__(self) -> None:
        """Validate tokenizer configuration."""
        if self.vocab_size <= 0:
            raise InvalidModelConfigError(f"vocab_size must be > 0, got {self.vocab_size}")
        if self.pad_token_id < 0 or self.eos_token_id < 0:
            raise InvalidModelConfigError("Special token IDs must be >= 0")
