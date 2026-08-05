"""
GenerationConfig module defining parameters for auto-regressive inference sampling.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from .exceptions import InvalidModelConfigError


@dataclass
class GenerationConfig:
    """
    Configuration blueprint for auto-regressive GPT text generation & inference sampling.
    
    Attributes:
        temperature: Temperature scaling float (0.0 = greedy deterministic, >1.0 = creative) (default: 0.7).
        top_k: Top-K token filtering limit integer (0 = disabled) (default: 50).
        top_p: Top-P / Nucleus sampling cumulative probability float (0.0 to 1.0) (default: 0.9).
        max_new_tokens: Maximum number of tokens to generate per inference call (default: 100).
        min_new_tokens: Minimum number of tokens to generate before stopping (default: 0).
        repetition_penalty: Repetition penalty coefficient (>= 1.0) (default: 1.1).
        presence_penalty: Presence penalty float (default: 0.0).
        frequency_penalty: Frequency penalty float (default: 0.0).
        stop_tokens: List of token IDs that immediately halt generation (default: empty list).
        eos_token_id: End of sequence token ID (default: 3).
        stream_output: Whether to yield tokens lazily step-by-step during generation (default: True).
    """
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    max_new_tokens: int = 100
    min_new_tokens: int = 0
    repetition_penalty: float = 1.1
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop_tokens: List[int] = field(default_factory=list)
    eos_token_id: int = 3
    stream_output: bool = True

    def __post_init__(self) -> None:
        """Validate generation parameters."""
        if self.temperature < 0.0:
            raise InvalidModelConfigError(f"temperature must be >= 0.0, got {self.temperature}")
        if self.top_k < 0:
            raise InvalidModelConfigError(f"top_k must be >= 0, got {self.top_k}")
        if not (0.0 <= self.top_p <= 1.0):
            raise InvalidModelConfigError(f"top_p must be between 0.0 and 1.0, got {self.top_p}")
        if self.max_new_tokens <= 0:
            raise InvalidModelConfigError(f"max_new_tokens must be > 0, got {self.max_new_tokens}")
        if self.repetition_penalty < 1.0:
            raise InvalidModelConfigError(f"repetition_penalty must be >= 1.0, got {self.repetition_penalty}")
