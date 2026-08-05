"""
Streaming Dataset Splitter module for deterministic train/validation partitioning.
"""

import random
from typing import List
from .binary_serializer import BinarySerializer
from .exceptions import InvalidSplitError


class DatasetSplitter:
    """
    Streaming dataset splitter.
    
    Assigns incoming encoded document token streams to either train.bin or validation.bin
    incrementally as they stream through the pipeline.
    
    Guarantees:
    - Never waits for full corpus encoding to complete.
    - Deterministic partitioning using seeded pseudo-random number generator (PRNG).
    - Constant memory usage.
    """

    def __init__(
        self,
        train_serializer: BinarySerializer,
        val_serializer: BinarySerializer,
        train_split: float = 0.95,
        seed: int = 42,
    ) -> None:
        """
        Initialize DatasetSplitter.
        
        Args:
            train_serializer: BinarySerializer instance for train.bin.
            val_serializer: BinarySerializer instance for validation.bin.
            train_split: Fraction of documents assigned to training set (0.0 < train_split < 1.0).
            seed: Integer seed for reproducible random assignment.
        """
        if not (0.0 < train_split < 1.0):
            raise InvalidSplitError(
                f"Invalid train_split ratio: {train_split}. Must be strictly between 0.0 and 1.0."
            )

        self.train_serializer = train_serializer
        self.val_serializer = val_serializer
        self.train_split = train_split
        self.seed = seed
        self.rng = random.Random(seed)

        self.train_tokens_count: int = 0
        self.val_tokens_count: int = 0
        self.train_docs_count: int = 0
        self.val_docs_count: int = 0

    def process_document(self, token_ids: List[int]) -> str:
        """
        Assign an encoded document token stream to train or validation split and write immediately.
        
        Args:
            token_ids: List of integer token IDs for one document.
            
        Returns:
            Destination string ('train', 'val', or 'skipped').
        """
        if not token_ids:
            return "skipped"

        # Uniform random float in [0.0, 1.0)
        draw = self.rng.random()

        if draw < self.train_split:
            self.train_serializer.write_tokens(token_ids)
            self.train_tokens_count += len(token_ids)
            self.train_docs_count += 1
            return "train"
        else:
            self.val_serializer.write_tokens(token_ids)
            self.val_tokens_count += len(token_ids)
            self.val_docs_count += 1
            return "val"

    def close(self) -> None:
        """Close both train and validation serializers."""
        self.train_serializer.close()
        self.val_serializer.close()
