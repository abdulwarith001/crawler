"""
Main CorpusEncoder orchestrator module coordinating the streaming encoding pipeline.
"""

import os
import time
from typing import Any, Callable, Dict, Optional
from llm.tokenizer.tokenizer import Tokenizer

from .binary_serializer import BinarySerializer
from .config import EncoderConfig
from .corpus_reader import CorpusReader
from .dataset_splitter import DatasetSplitter
from .document_encoder import DocumentEncoder


class CorpusEncoder:
    """
    Pipeline orchestrator for streaming corpus encoding.
    
    Coordinates the stage pipeline:
    CorpusReader (read stream)
      ↓
    DocumentEncoder (tokenization + EOS)
      ↓
    DatasetSplitter (seeded PRNG split decision)
      ↓
    BinarySerializer (uint16/uint32 binary buffering & disk write)
    
    Guarantees:
    - Never accumulates full corpus or token dataset in memory.
    - Tracks document and token metrics.
    - Minimal business logic inside orchestrator.
    """

    def __init__(
        self,
        config: EncoderConfig,
        tokenizer: Tokenizer,
    ) -> None:
        """
        Initialize CorpusEncoder orchestrator.
        
        Args:
            config: EncoderConfig instance.
            tokenizer: Loaded, trained Tokenizer instance.
        """
        self.config = config
        self.tokenizer = tokenizer

        # 1. Initialize CorpusReader
        self.reader = CorpusReader(config.corpus_path)

        # 2. Initialize DocumentEncoder
        self.doc_encoder = DocumentEncoder(tokenizer, append_eos=config.append_eos)

        # 3. Initialize BinarySerializers for train and validation outputs
        train_path = os.path.join(config.output_dir, "train.bin")
        val_path = os.path.join(config.output_dir, "validation.bin")
        vocab_size = len(tokenizer.vocab)

        self.train_serializer = BinarySerializer(
            file_path=train_path,
            vocab_size=vocab_size,
            buffer_size=config.buffer_size,
        )
        self.val_serializer = BinarySerializer(
            file_path=val_path,
            vocab_size=vocab_size,
            buffer_size=config.buffer_size,
        )

        # 4. Initialize DatasetSplitter
        self.splitter = DatasetSplitter(
            train_serializer=self.train_serializer,
            val_serializer=self.val_serializer,
            train_split=config.train_split,
            seed=config.seed,
        )

        # Metrics tracking
        self.total_documents: int = 0
        self.skipped_documents: int = 0
        self.total_tokens: int = 0

    def encode(self, progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
        """
        Execute the streaming encoding pipeline across the full corpus.
        
        Args:
            progress_callback: Optional callback function invoked periodically with metrics dict.
            
        Returns:
            Dictionary containing complete pipeline stats and metrics.
        """
        start_time = time.time()
        last_callback_time = start_time

        for doc in self.reader:
            self.total_documents += 1

            # Encode single document
            tokens = self.doc_encoder.encode_document(doc)

            if not tokens:
                self.skipped_documents += 1
                continue

            # Stream into train/val split
            self.splitter.process_document(tokens)
            self.total_tokens += len(tokens)

            # Invoke optional progress callback
            now = time.time()
            if progress_callback and (self.total_documents % 10000 == 0 or now - last_callback_time >= 2.0):
                elapsed = max(0.001, now - start_time)
                progress_callback({
                    "total_documents": self.total_documents,
                    "skipped_documents": self.skipped_documents,
                    "total_tokens": self.total_tokens,
                    "train_tokens": self.splitter.train_tokens_count,
                    "val_tokens": self.splitter.val_tokens_count,
                    "docs_per_sec": round(self.total_documents / elapsed, 1),
                    "tokens_per_sec": round(self.total_tokens / elapsed, 1),
                    "elapsed_time": round(elapsed, 2),
                })
                last_callback_time = now

        # Flush buffers and close dataset files
        self.splitter.close()
        total_elapsed = round(time.time() - start_time, 4)

        avg_tokens_per_doc = round(
            self.total_tokens / max(1, (self.total_documents - self.skipped_documents)), 2
        )

        stats = {
            "corpus_path": self.config.corpus_path,
            "tokenizer_path": self.config.tokenizer_path,
            "vocab_size": len(self.tokenizer.vocab),
            "dtype": self.train_serializer.dtype_str,
            "train_split": self.config.train_split,
            "seed": self.config.seed,
            "total_documents": self.total_documents,
            "skipped_documents": self.skipped_documents,
            "total_tokens": self.total_tokens,
            "train_tokens": self.splitter.train_tokens_count,
            "val_tokens": self.splitter.val_tokens_count,
            "train_docs": self.splitter.train_docs_count,
            "val_docs": self.splitter.val_docs_count,
            "average_tokens_per_document": avg_tokens_per_doc,
            "encoding_time_seconds": total_elapsed,
            "docs_per_second": round(self.total_documents / max(0.001, total_elapsed), 1),
            "tokens_per_second": round(self.total_tokens / max(0.001, total_elapsed), 1),
            "train_binary_bytes": self.train_serializer.total_bytes_written,
            "val_binary_bytes": self.val_serializer.total_bytes_written,
            "output_dir": self.config.output_dir,
        }

        return stats
