"""
GPTDataModule for managing train, validation, and test dataset loaders.
"""

import os
from typing import Optional
from llm.dataset.dataset import GPTDataset
from .config import TrainingConfig
from .dataloader import GPTDataLoader
from .exceptions import DataLoaderError


class GPTDataModule:
    """
    High-level DataModule organizing training, validation, and test data pipelines.
    
    Responsibilities:
    - Automatically discovers train.bin, validation.bin, test.bin, and metadata.json under dataset_dir.
    - Instantiates train, validation, and test GPTDatasets.
    - Exposes train_dataloader(), val_dataloader(), and test_dataloader() methods.
    """

    def __init__(
        self,
        dataset_dir: str = "data",
        metadata_path: Optional[str] = None,
        config: Optional[TrainingConfig] = None,
    ) -> None:
        """
        Initialize GPTDataModule.
        
        Args:
            dataset_dir: Directory containing train.bin, validation.bin, and optional test.bin.
            metadata_path: Optional path to metadata.json (default: dataset_dir/metadata.json).
            config: Optional TrainingConfig instance.
        """
        self.dataset_dir = dataset_dir
        self.metadata_path = metadata_path or os.path.join(dataset_dir, "metadata.json")
        self.config = config or TrainingConfig()

        self.train_bin = os.path.join(dataset_dir, "train.bin")
        self.val_bin = os.path.join(dataset_dir, "validation.bin")
        self.test_bin = os.path.join(dataset_dir, "test.bin")

        if not os.path.exists(self.train_bin):
            raise DataLoaderError(f"Training binary dataset not found: '{self.train_bin}'")
        if not os.path.exists(self.val_bin):
            raise DataLoaderError(f"Validation binary dataset not found: '{self.val_bin}'")

        # Lazy dataset handles
        self._train_dataset: Optional[GPTDataset] = None
        self._val_dataset: Optional[GPTDataset] = None
        self._test_dataset: Optional[GPTDataset] = None

    def setup(self) -> None:
        """Initialize train, validation, and test GPTDatasets."""
        if self._train_dataset is None:
            self._train_dataset = GPTDataset(
                file_path=self.train_bin,
                metadata_path=self.metadata_path,
                context_length=self.config.context_length,
                stride=self.config.stride,
                return_tensors="pt",
            )
        if self._val_dataset is None:
            self._val_dataset = GPTDataset(
                file_path=self.val_bin,
                metadata_path=self.metadata_path,
                context_length=self.config.context_length,
                stride=self.config.stride,
                return_tensors="pt",
            )
        if self._test_dataset is None and os.path.exists(self.test_bin):
            self._test_dataset = GPTDataset(
                file_path=self.test_bin,
                metadata_path=self.metadata_path,
                context_length=self.config.context_length,
                stride=self.config.stride,
                return_tensors="pt",
            )

    def train_dataloader(self) -> GPTDataLoader:
        """
        Return training GPTDataLoader.
        """
        self.setup()
        return GPTDataLoader(
            dataset=self._train_dataset,
            config=self.config,
            shuffle=self.config.shuffle,
        )

    def val_dataloader(self) -> GPTDataLoader:
        """
        Return validation GPTDataLoader (unshuffled for evaluation).
        """
        self.setup()
        return GPTDataLoader(
            dataset=self._val_dataset,
            config=self.config,
            shuffle=False,  # Never shuffle validation sets
        )

    def test_dataloader(self) -> Optional[GPTDataLoader]:
        """
        Return test GPTDataLoader if test.bin exists (unshuffled for benchmark evaluation).
        """
        self.setup()
        if self._test_dataset is None:
            return None
        return GPTDataLoader(
            dataset=self._test_dataset,
            config=self.config,
            shuffle=False,  # Never shuffle test sets
        )

    def close(self) -> None:
        """Close dataset handles."""
        if self._train_dataset is not None:
            self._train_dataset.close()
        if self._val_dataset is not None:
            self._val_dataset.close()
        if self._test_dataset is not None:
            self._test_dataset.close()

    def __enter__(self) -> "GPTDataModule":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
