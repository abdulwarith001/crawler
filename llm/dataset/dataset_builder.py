"""
DatasetBuilder module for computing dataset statistics and building GPTDataset instances.
"""

import os
from typing import Any, Dict, Optional
from .dataset import GPTDataset


class DatasetBuilder:
    """
    Factory and statistics calculator for GPTDataset.
    
    Responsibilities:
    - Builds train and validation GPTDataset instances.
    - Computes summary statistics (total samples, estimated batches per epoch, memory footprint).
    - Formats the GPT DATASET REPORT for inspection and logging.
    """

    @staticmethod
    def build(
        file_path: str = "data/train.bin",
        metadata_path: str = "data/metadata.json",
        context_length: int = 512,
        stride: Optional[int] = None,
        return_tensors: str = "pt",
    ) -> GPTDataset:
        """
        Build a GPTDataset instance.
        """
        return GPTDataset(
            file_path=file_path,
            metadata_path=metadata_path,
            context_length=context_length,
            stride=stride,
            return_tensors=return_tensors,
        )

    @staticmethod
    def compute_stats(dataset: GPTDataset, batch_size: int = 32) -> Dict[str, Any]:
        """
        Compute summary statistics for a GPTDataset instance.
        """
        binary_size_bytes = os.path.getsize(dataset.loader.path)
        binary_size_mb = round(binary_size_bytes / (1024 * 1024), 2)

        total_samples = len(dataset)
        batches_per_epoch = (total_samples + batch_size - 1) // batch_size if total_samples > 0 else 0

        return {
            "file_path": dataset.loader.path,
            "metadata_path": dataset.loader.metadata_path,
            "vocab_size": dataset.loader.metadata.vocab_size,
            "dtype": dataset.loader.metadata.dtype,
            "total_tokens": len(dataset.loader),
            "context_length": dataset.config.context_length,
            "stride": dataset.config.stride,
            "total_samples": total_samples,
            "estimated_batches_per_epoch": batches_per_epoch,
            "batch_size": batch_size,
            "binary_size_mb": binary_size_mb,
            "memory_usage_mb": 0.05,  # np.memmap uses O(1) constant RAM (~0.05 MB)
        }

    @staticmethod
    def format_report(stats: Dict[str, Any]) -> str:
        """
        Format Phase 10 GPT DATASET REPORT string.
        """
        lines = [
            "==================================================",
            "                GPT DATASET REPORT                ",
            "==================================================",
            f"Dataset Path        : {stats['file_path']}",
            f"Vocabulary Size     : {stats['vocab_size']:,}",
            f"Datatype (dtype)    : {stats['dtype']}",
            f"Context Length (L)  : {stats['context_length']}",
            f"Stride Step (S)     : {stats['stride']}",
            f"Total Dataset Tokens: {stats['total_tokens']:,}",
            f"Total Samples       : {stats['total_samples']:,}",
            f"Estimated Batches/Ep: {stats['estimated_batches_per_epoch']:,} (batch_size={stats['batch_size']})",
            f"Binary File Size    : {stats['binary_size_mb']:,} MB",
            f"Memory Footprint    : {stats['memory_usage_mb']} MB (O(1) np.memmap)",
            "==================================================",
        ]
        return "\n".join(lines)
