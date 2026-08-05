"""
Metadata Generator module for computing SHA-256 hashes and saving dataset metadata.json.
"""

import hashlib
import json
import os
import time
from typing import Any, Dict


def compute_file_sha256(file_path: str, chunk_size: int = 65536) -> str:
    """
    Compute SHA-256 checksum of a file in streaming chunks.
    
    Guarantees constant memory consumption regardless of file size.
    """
    if not os.path.exists(file_path):
        return "N/A"

    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)

    return hasher.hexdigest()


class MetadataGenerator:
    """
    Generates and saves the metadata.json manifest for encoded binary datasets.
    """

    def generate_and_save(
        self,
        output_dir: str,
        stats: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Generate metadata dictionary, compute SHA-256 checksums, and write metadata.json.
        
        Args:
            output_dir: Path to directory where metadata.json will be saved.
            stats: Dictionary of pipeline execution stats.
            
        Returns:
            Complete metadata dictionary.
        """
        os.makedirs(output_dir, exist_ok=True)

        corpus_path = stats.get("corpus_path", "")
        tokenizer_path = stats.get("tokenizer_path", "")

        # Compute streaming SHA-256 hashes for reproducibility verification
        corpus_hash = compute_file_sha256(corpus_path)
        
        tokenizer_json = os.path.join(tokenizer_path, "tokenizer.json") if tokenizer_path else ""
        tokenizer_hash = compute_file_sha256(tokenizer_json)

        metadata = {
            "corpus_path": corpus_path,
            "tokenizer_path": tokenizer_path,
            "tokenizer_version": "1.0.0",
            "vocab_size": stats.get("vocab_size", 32000),
            "dtype": stats.get("dtype", "uint16"),
            "train_split": stats.get("train_split", 0.95),
            "seed": stats.get("seed", 42),
            "total_documents": stats.get("total_documents", 0),
            "skipped_documents": stats.get("skipped_documents", 0),
            "total_tokens": stats.get("total_tokens", 0),
            "train_tokens": stats.get("train_tokens", 0),
            "validation_tokens": stats.get("val_tokens", 0),
            "average_tokens_per_document": stats.get("average_tokens_per_document", 0.0),
            "encoding_time_seconds": stats.get("encoding_time_seconds", 0.0),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "corpus_sha256": corpus_hash,
            "tokenizer_sha256": tokenizer_hash,
        }

        metadata_path = os.path.join(output_dir, "metadata.json")
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        return metadata
