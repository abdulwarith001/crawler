"""
DatasetLoader module for memory-mapping binary token datasets using NumPy.
"""

import os
from typing import Optional
import numpy as np

from .exceptions import DatasetFileNotFoundError, DatasetMismatchError
from .metadata import DatasetMetadata


class DatasetLoader:
    """
    Zero-copy memory-mapped loader for binary token datasets.
    
    Responsibilities:
    - Load train.bin or validation.bin via np.memmap.
    - Parse metadata.json to detect uint16 / uint32 data types.
    - Never load binary dataset contents into RAM.
    - Support multi-gigabyte or multi-terabyte datasets with O(1) memory footprint.
    """

    def __init__(self, path: str, metadata: str = "data/metadata.json") -> None:
        """
        Initialize DatasetLoader with file path and metadata manifest path.
        
        Args:
            path: Path to binary dataset file (e.g. 'data/train.bin').
            metadata: Path to metadata manifest (e.g. 'data/metadata.json').
        """
        self.path = path
        self.metadata_path = metadata

        if not os.path.exists(self.path):
            from .exceptions import DatasetFileNotFoundError
            raise DatasetFileNotFoundError(f"Binary dataset file not found at '{self.path}'")

        # 1. Resolve metadata manifest path
        resolved_metadata_path = self.metadata_path
        if not os.path.exists(resolved_metadata_path):
            sibling_metadata = os.path.join(os.path.dirname(self.path), "metadata.json")
            if os.path.exists(sibling_metadata):
                resolved_metadata_path = sibling_metadata

        if os.path.exists(resolved_metadata_path):
            self.metadata = DatasetMetadata.load(resolved_metadata_path)
        else:
            # Fallback to standard uint16 (vocab_size < 65536)
            self.metadata = DatasetMetadata(
                corpus_path="",
                tokenizer_path="models/v2/tokenizer",
                tokenizer_version="v2",
                vocab_size=32768,
                dtype="uint16",
                train_split=0.9,
                seed=42,
                total_documents=0,
                skipped_documents=0,
                total_tokens=0,
                train_tokens=0,
                validation_tokens=0,
                average_tokens_per_document=0.0,
                encoding_time_seconds=0.0,
                created_at="",
                corpus_sha256="",
                tokenizer_sha256="",
            )

        # 2. Determine NumPy dtype
        if self.metadata.dtype == "uint16" or self.metadata.vocab_size < 65536:
            self.dtype = np.uint16
            self.bytes_per_token = 2
        else:
            self.dtype = np.uint32
            self.bytes_per_token = 4

        # 3. Verify file size matches data type alignment
        file_size_bytes = os.path.getsize(self.path)
        if file_size_bytes % self.bytes_per_token != 0:
            raise DatasetMismatchError(
                f"File size {file_size_bytes} bytes is not aligned to dtype {self.dtype} ({self.bytes_per_token} bytes/token)"
            )

        self.total_tokens: int = file_size_bytes // self.bytes_per_token

        # 4. Memory-map binary token array in read-only mode
        self.tokens: np.memmap = np.memmap(
            self.path,
            dtype=self.dtype,
            mode="r",
            shape=(self.total_tokens,),
        )

    def __len__(self) -> int:
        """Return total number of tokens in the memory-mapped dataset."""
        return self.total_tokens

    def __getitem__(self, idx: int) -> int:
        """Access token ID at index with O(1) time complexity."""
        return int(self.tokens[idx])

    def close(self) -> None:
        """Close memory-mapped file handle."""
        if hasattr(self, "tokens") and isinstance(self.tokens, np.memmap):
            self.tokens._mmap.close()

    def __enter__(self) -> "DatasetLoader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
