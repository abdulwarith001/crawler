"""
Lazy Sample Generator module for zero-copy memory-mapped sample generation.
"""

from typing import Dict, Tuple, Union
import numpy as np

from .context_window import ContextWindow
from .dataset_loader import DatasetLoader


class SampleGenerator:
    """
    Lazy Sample Generator.
    
    Responsibilities:
    - Generates training samples on demand when requested.
    - Zero pre-computation: Never creates or stores sample lists in RAM.
    - Zero-copy slicing: Leverages np.memmap slice views to extract x and y.
    - Produces input_ids (x = tokens[start : start + L]) and labels (y = tokens[start + 1 : start + L + 1]).
    """

    def __init__(self, loader: DatasetLoader, context_window: ContextWindow) -> None:
        """
        Initialize SampleGenerator.
        
        Args:
            loader: DatasetLoader instance containing memory-mapped tokens.
            context_window: ContextWindow calculator instance.
        """
        self.loader = loader
        self.context_window = context_window

    def generate_sample(self, sample_idx: int) -> Dict[str, np.ndarray]:
        """
        Generate a single training sample lazily.
        
        Args:
            sample_idx: Integer sample index in range [0, total_samples).
            
        Returns:
            Dictionary with 'input_ids' (x) and 'labels' (y) numpy arrays.
        """
        start, end = self.context_window.get_window_slice(sample_idx)
        
        # Zero-copy memory-mapped slice window of length (context_length + 1)
        window = self.loader.tokens[start:end]

        x = window[:-1]
        y = window[1:]

        return {
            "input_ids": x,
            "labels": y,
        }

    def generate_sample_tuple(self, sample_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a single training sample lazily returning tuple (x, y).
        """
        sample_dict = self.generate_sample(sample_idx)
        return sample_dict["input_ids"], sample_dict["labels"]
