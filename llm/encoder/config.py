"""
Configuration options for Corpus Encoder pipeline.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EncoderConfig:
    """
    Configuration options for streaming corpus encoding.
    
    Attributes:
        corpus_path: Path to the raw text corpus file.
        tokenizer_path: Directory path to trained tokenizer model.
        output_dir: Output directory where binary files (train.bin, validation.bin, metadata.json) will be saved.
        train_split: Fraction of documents assigned to training set (e.g. 0.95 for 95% train, 5% val).
        seed: Random seed for deterministic train/val splitting.
        append_eos: Whether to append the <eos> token ID to the end of each encoded document.
        buffer_size: Number of token IDs to buffer in memory before writing to disk binaries.
    """
    corpus_path: str = "output/dev-to.corpus.txt"
    tokenizer_path: str = "models/tokenizer"
    output_dir: str = "data"
    train_split: float = 0.95
    seed: int = 42
    append_eos: bool = True
    buffer_size: int = 1_000_000
