"""
Context Window Calculator module for index slicing and sample math.
"""

from typing import Tuple
from .exceptions import ContextLengthError


class ContextWindow:
    """
    Context Window calculator.
    
    Responsibilities:
    - Computes auto-regressive context slicing windows (x = tokens[start : start + L], y = tokens[start+1 : start+L+1]).
    - Calculates total valid samples count based on dataset size, context_length, and stride.
    - Provides O(1) index-to-slice conversion.
    """

    def __init__(self, total_tokens: int, context_length: int, stride: int = 1) -> None:
        """
        Initialize ContextWindow calculator.
        
        Args:
            total_tokens: Total count of tokens in binary dataset.
            context_length: Sequence length L for GPT context window (e.g. 512).
            stride: Step stride size between consecutive training samples (default: 1).
        """
        if context_length <= 0:
            raise ContextLengthError(f"context_length must be > 0, got {context_length}")
        if stride <= 0:
            raise ContextLengthError(f"stride must be > 0, got {stride}")

        self.total_tokens = total_tokens
        self.context_length = context_length
        self.stride = stride

        # Total tokens required for 1 sample (x + shifted y) is context_length + 1
        required_window = context_length + 1
        if total_tokens < required_window:
            self.total_samples = 0
        else:
            self.total_samples = (total_tokens - context_length - 1) // stride + 1

    def get_start_index(self, sample_idx: int) -> int:
        """
        Get dataset token start index for a given sample index.
        """
        if sample_idx < 0 or sample_idx >= self.total_samples:
            raise IndexError(f"Sample index {sample_idx} out of range [0, {self.total_samples})")
        return sample_idx * self.stride

    def get_window_slice(self, sample_idx: int) -> Tuple[int, int]:
        """
        Get (start, end) index range for memory-mapping the full (L + 1) window slice.
        """
        start = self.get_start_index(sample_idx)
        end = start + self.context_length + 1
        return start, end
