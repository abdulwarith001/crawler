"""
Configuration definitions for GPTDataset and ContextWindow.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DatasetConfig:
    """
    Configuration options for GPTDataset building and sampling.
    
    Attributes:
        file_path: Path to binary token dataset (e.g. data/train.bin).
        metadata_path: Path to metadata manifest (e.g. data/metadata.json).
        context_length: Transformer context window sequence length L (e.g. 512, 1024, 2048, 4096).
        stride: Step stride between consecutive training samples (default: 1 or context_length).
    """
    file_path: str = "data/train.bin"
    metadata_path: str = "data/metadata.json"
    context_length: int = 512
    stride: Optional[int] = None

    def __post_init__(self) -> None:
        if self.stride is None or self.stride <= 0:
            # Default stride equal to context_length if not specified or invalid
            self.stride = self.context_length
