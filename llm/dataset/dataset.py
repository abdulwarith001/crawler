"""
PyTorch-compatible GPTDataset module for zero-copy memory-mapped model training.
"""

from typing import Any, Dict, Optional, Tuple, Union
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset as TorchDataset
    HAS_TORCH = True
except ImportError:
    TorchDataset = object  # Fallback base class
    HAS_TORCH = False

from .config import DatasetConfig
from .context_window import ContextWindow
from .dataset_loader import DatasetLoader
from .metadata import DatasetMetadata
from .sample_generator import SampleGenerator


class GPTDataset(TorchDataset):
    """
    PyTorch-compatible Dataset for auto-regressive GPT model pre-training.
    
    Combines:
    - DatasetLoader (zero-copy memory-mapped np.memmap binary tokens)
    - ContextWindow (index slicing math & context length boundaries)
    - SampleGenerator (lazy x and shifted y target generation)
    """

    def __init__(
        self,
        file_path: str = "data/train.bin",
        metadata_path: str = "data/metadata.json",
        context_length: int = 512,
        stride: Optional[int] = None,
        return_tensors: str = "pt",
    ) -> None:
        """
        Initialize GPTDataset.
        
        Args:
            file_path: Path to binary dataset (e.g. data/train.bin).
            metadata_path: Path to dataset metadata manifest (e.g. data/metadata.json).
            context_length: Context window sequence length L (e.g. 512, 1024, 2048).
            stride: Stride step size between samples (default: equal to context_length).
            return_tensors: Tensor return format ('pt' for PyTorch Tensors, 'np' for NumPy arrays).
        """
        self.config = DatasetConfig(
            file_path=file_path,
            metadata_path=metadata_path,
            context_length=context_length,
            stride=stride,
        )
        self.return_tensors = return_tensors.lower()

        # 1. Load memory-mapped binary dataset
        self.loader = DatasetLoader(
            path=self.config.file_path,
            metadata=self.config.metadata_path,
        )

        # 2. Initialize ContextWindow calculator
        self.context_window = ContextWindow(
            total_tokens=len(self.loader),
            context_length=self.config.context_length,
            stride=self.config.stride,
        )

        # 3. Initialize lazy SampleGenerator
        self.generator = SampleGenerator(
            loader=self.loader,
            context_window=self.context_window,
        )

    def __len__(self) -> int:
        """Return total number of training samples in dataset."""
        return self.context_window.total_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get sample at index idx with input_ids (x) and labels (y = x shifted by 1).
        
        Args:
            idx: Sample index in range [0, total_samples).
            
        Returns:
            Dictionary containing 'input_ids' and 'labels'.
        """
        sample_dict = self.generator.generate_sample(idx)
        x_np = sample_dict["input_ids"]
        y_np = sample_dict["labels"]

        if self.return_tensors == "pt" and HAS_TORCH:
            # Convert to PyTorch int64 (long) tensors for PyTorch model loss compatibility
            return {
                "input_ids": torch.from_numpy(x_np.astype(np.int64)),
                "labels": torch.from_numpy(y_np.astype(np.int64)),
            }
        else:
            return {
                "input_ids": x_np,
                "labels": y_np,
            }

    def get_sample_tuple(self, idx: int) -> Tuple[Any, Any]:
        """
        Convenience method returning tuple (input_ids, labels).
        """
        sample = self[idx]
        return sample["input_ids"], sample["labels"]

    def close(self) -> None:
        """Close memory-mapped loader handle."""
        self.loader.close()

    def __enter__(self) -> "GPTDataset":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
