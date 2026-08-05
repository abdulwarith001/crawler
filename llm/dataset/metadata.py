"""
Metadata parser and validator for GPT Dataset Builder.
"""

import json
import os
from dataclasses import dataclass
from typing import Any, Dict
from .exceptions import MetadataInvalidError


@dataclass
class DatasetMetadata:
    """
    Parsed metadata manifest describing binary dataset parameters.
    """
    corpus_path: str
    tokenizer_path: str
    tokenizer_version: str
    vocab_size: int
    dtype: str
    train_split: float
    seed: int
    total_documents: int
    skipped_documents: int
    total_tokens: int
    train_tokens: int
    validation_tokens: int
    average_tokens_per_document: float
    encoding_time_seconds: float
    created_at: str
    corpus_sha256: str
    tokenizer_sha256: str

    @classmethod
    def load(cls, metadata_path: str) -> "DatasetMetadata":
        """
        Load and validate metadata.json file.
        
        Args:
            metadata_path: Path to metadata.json manifest.
            
        Returns:
            DatasetMetadata instance.
        """
        if not os.path.exists(metadata_path):
            raise MetadataInvalidError(f"Metadata file not found: '{metadata_path}'")

        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                data: Dict[str, Any] = json.load(f)
        except Exception as e:
            raise MetadataInvalidError(f"Failed to parse metadata JSON at '{metadata_path}': {e}")

        required_keys = ["vocab_size", "dtype", "train_tokens", "validation_tokens"]
        for key in required_keys:
            if key not in data:
                raise MetadataInvalidError(f"Missing required key '{key}' in metadata.json")

        return cls(
            corpus_path=data.get("corpus_path", ""),
            tokenizer_path=data.get("tokenizer_path", ""),
            tokenizer_version=data.get("tokenizer_version", "1.0.0"),
            vocab_size=int(data["vocab_size"]),
            dtype=str(data["dtype"]),
            train_split=float(data.get("train_split", 0.95)),
            seed=int(data.get("seed", 42)),
            total_documents=int(data.get("total_documents", 0)),
            skipped_documents=int(data.get("skipped_documents", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            train_tokens=int(data["train_tokens"]),
            validation_tokens=int(data["validation_tokens"]),
            average_tokens_per_document=float(data.get("average_tokens_per_document", 0.0)),
            encoding_time_seconds=float(data.get("encoding_time_seconds", 0.0)),
            created_at=str(data.get("created_at", "")),
            corpus_sha256=str(data.get("corpus_sha256", "")),
            tokenizer_sha256=str(data.get("tokenizer_sha256", "")),
        )
