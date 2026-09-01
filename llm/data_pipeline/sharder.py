"""
ParallelTokenizerSharder (Stages 6 & 7) streaming tokens into dynamic 50M-token binary chunks.
"""

import hashlib
import os
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
import numpy as np

from .normalizer import DocumentNormalizer
from .filters import CompositeQualityFilter
from .deduplicator import PipelineDeduplicator
from .decontaminator import BenchmarkDecontaminator


class ShardWriter:
    """
    Writes token sequences into fixed-size binary array chunk files (.bin).
    """

    def __init__(
        self,
        output_dir: str,
        tokens_per_shard: int = 50000000,
        dtype: np.dtype = np.uint16,
        domain: str = "general",
        worker_id: Optional[int] = None,
        split_name: str = "train",
        on_shard_created: Optional[Any] = None,
    ) -> None:
        self.output_dir = output_dir
        self.tokens_per_shard = tokens_per_shard
        self.dtype = np.dtype(dtype)
        self.domain = domain
        self.worker_id = worker_id
        self.split_name = split_name
        self.on_shard_created = on_shard_created
        os.makedirs(output_dir, exist_ok=True)
        # Auto-detect existing shards to ensure safe resumption
        self.shard_index: int = 0
        if os.path.exists(output_dir):
            prefix = f"shard_w{worker_id:02d}_" if worker_id is not None else "shard_"
            existing = [f for f in os.listdir(output_dir) if f.startswith(prefix) and f.endswith(".bin")]
            if existing:
                indices = []
                for f in existing:
                    try:
                        num_part = f[len(prefix):].replace(".bin", "").split("_")[-1]
                        indices.append(int(num_part))
                    except ValueError:
                        pass
                if indices:
                    self.shard_index = max(indices) + 1

        self.total_tokens_written: int = 0
        self.written_shards: List[Dict[str, Any]] = []
        
        # Zero-Memory Streaming Shard State
        self.current_file = None
        self.current_file_path: Optional[str] = None
        self.current_shard_tokens: int = 0
        self.hasher = hashlib.sha256()

    def _open_new_shard(self) -> None:
        """Open a new temporary binary shard file on disk."""
        os.makedirs(self.output_dir, exist_ok=True)
        if self.worker_id is not None:
            shard_filename = f"shard_w{self.worker_id:02d}_{self.shard_index:05d}.bin"
        else:
            shard_filename = f"shard_{self.shard_index:05d}.bin"
        self.final_file_path = os.path.join(self.output_dir, shard_filename)
        self.tmp_file_path = self.final_file_path + ".tmp"
        self.current_file_path = self.final_file_path
        self.current_file = open(self.tmp_file_path, "wb")
        self.current_shard_tokens = 0
        self.hasher = hashlib.sha256()

    def add_tokens(self, tokens: List[int]) -> None:
        """Write token sequence directly to active disk shard with zero RAM overhead."""
        if not tokens:
            return

        idx = 0
        total_toks = len(tokens)
        while idx < total_toks:
            if self.current_file is None:
                self._open_new_shard()

            space_in_shard = self.tokens_per_shard - self.current_shard_tokens
            chunk_len = min(space_in_shard, total_toks - idx)
            chunk = tokens[idx : idx + chunk_len]

            arr = np.array(chunk, dtype=self.dtype)
            raw_bytes = arr.tobytes()
            self.current_file.write(raw_bytes)
            self.hasher.update(raw_bytes)

            self.current_shard_tokens += chunk_len
            self.total_tokens_written += chunk_len
            idx += chunk_len

            if self.current_shard_tokens >= self.tokens_per_shard:
                self._close_current_shard()

    def _close_current_shard(self) -> None:
        """Close active disk shard and atomically rename from .tmp to .bin."""
        if self.current_file is not None:
            self.current_file.flush()
            self.current_file.close()
            self.current_file = None

            # Atomically rename .tmp -> .bin only when 100% complete
            if os.path.exists(self.tmp_file_path):
                os.replace(self.tmp_file_path, self.final_file_path)

            file_size = os.path.getsize(self.final_file_path) if os.path.exists(self.final_file_path) else 0
            sha256 = self.hasher.hexdigest()
            shard_filename = os.path.basename(self.final_file_path)

            shard_info = {
                "shard_file": shard_filename,
                "shard_path": self.final_file_path,
                "tokens": self.current_shard_tokens,
                "size_bytes": file_size,
                "sha256": sha256,
                "shard_index": self.shard_index,
                "domain": self.domain,
                "split": self.split_name,
                "worker_id": self.worker_id,
            }
            self.written_shards.append(shard_info)
            self.shard_index += 1

            if self.on_shard_created:
                try:
                    self.on_shard_created(shard_info)
                except Exception:
                    pass

    def close(self) -> List[Dict[str, Any]]:
        """Flush and finalize active disk shard."""
        if self.current_file is not None and self.current_shard_tokens > 0:
            self._close_current_shard()
        elif self.current_file is not None:
            self.current_file.close()
            self.current_file = None
            if self.current_file_path and os.path.exists(self.current_file_path) and os.path.getsize(self.current_file_path) == 0:
                os.remove(self.current_file_path)
        return self.written_shards


# Alias for backward compatibility
BinaryShardWriter = ShardWriter


class DataPipelineOrchestrator:
    """
    Full 8-Stage Curation & Sharding Engine.
    """

    def __init__(
        self,
        tokenizer: Any,
        output_dir: str,
        domain: str = "general",
        tokens_per_shard: int = 50_000_000,
        dtype: str = "uint32",
        enable_dedup: bool = True,
        enable_decontam: bool = True,
        max_shards: Optional[int] = None,
        split: Optional[Any] = None,
        target_tokens: Optional[int] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.domain = domain
        self.tokens_per_shard = tokens_per_shard
        self.dtype = np.uint32 if dtype == "uint32" else np.uint16
        self.max_shards = max_shards
        self.split = split
        self.target_tokens = target_tokens

        # Pipeline stages
        self.normalizer = DocumentNormalizer()
        self.filter_engine = CompositeQualityFilter()
        self.deduplicator = PipelineDeduplicator(enable_exact=enable_dedup, enable_near=enable_dedup)
        self.decontaminator = BenchmarkDecontaminator() if enable_decontam else None

        # Tri-partition shard writers (train / val / test)
        self.train_writer = ShardWriter(
            output_dir=os.path.join(output_dir, "train"),
            tokens_per_shard=tokens_per_shard,
            dtype=self.dtype,
            domain=domain,
        )
        self.val_writer = ShardWriter(
            output_dir=os.path.join(output_dir, "val"),
            tokens_per_shard=max(min(tokens_per_shard // 10, 5000000), 1000),
            dtype=self.dtype,
            domain=domain,
        )
        self.test_writer = ShardWriter(
            output_dir=os.path.join(output_dir, "test"),
            tokens_per_shard=max(min(tokens_per_shard // 10, 5000000), 1000),
            dtype=self.dtype,
            domain=domain,
        )

        # Accounting stats
        self.documents_seen: int = 0
        self.documents_kept: int = 0
        self.documents_filtered: int = 0
        self.split_tokens = {"train": 0, "val": 0, "test": 0}

    def process_document_stream(self, document_stream: Iterator[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Stream documents through all 8 stages and write into train/val/test binary shards.
        """
        start_t = time.time()
        last_print_t = start_t
        last_print_tokens = 0

        if self.target_tokens:
            target_total_tokens = self.target_tokens
        elif self.max_shards:
            target_total_tokens = self.tokens_per_shard * self.max_shards
        else:
            target_total_tokens = self.tokens_per_shard

        # Precompute split thresholds (e.g. 98% train, 1% val, 1% test)
        train_ratio = getattr(self.split, "train", 0.98) if self.split else 0.98
        val_ratio = getattr(self.split, "val", 0.01) if self.split else 0.01
        thresh_train = int(train_ratio * 10000)
        thresh_val = thresh_train + int(val_ratio * 10000)

        batch_docs: List[Tuple[str, int]] = []
        batch_size = 512
        eos_id = getattr(self.tokenizer, "eos_id", 3)

        for doc in document_stream:
            if self.max_shards and len(self.train_writer.written_shards) >= self.max_shards:
                break
            if self.target_tokens and self.train_writer.total_tokens_written >= self.target_tokens:
                break

            self.documents_seen += 1
            raw_text = doc.get("text", "")
            meta = doc.get("metadata", {})

            # 1. Normalization
            clean_text = self.normalizer.normalize(raw_text)
            if not clean_text:
                self.documents_filtered += 1
                continue

            # 2. Quality Filtering
            passes_qf, qf_reason = self.filter_engine.filter_document(clean_text, domain=self.domain, metadata=meta)
            if not passes_qf:
                self.documents_filtered += 1
                continue

            # 3 & 4. Exact and Near Deduplication
            is_dup, dup_reason = self.deduplicator.is_duplicate(clean_text)
            if is_dup:
                continue

            # 5. Benchmark Decontamination
            if self.decontaminator:
                is_contam, contam_reason = self.decontaminator.is_contaminated(clean_text)
                if is_contam:
                    continue

            # 6. Accumulate clean documents into batch buffer for multi-core tokenization
            doc_hash_int = int(hashlib.md5(clean_text[:200].encode("utf-8")).hexdigest()[:6], 16) % 10000
            batch_docs.append((clean_text, doc_hash_int))
            self.documents_kept += 1

            if len(batch_docs) >= batch_size:
                self._flush_tokenization_batch(batch_docs, thresh_train, thresh_val, eos_id)
                batch_docs = []

            # Live Progress Display every 2 seconds or 1,000 docs
            now = time.time()
            if now - last_print_t >= 2.0 or self.documents_seen % 1000 == 0:
                cur_tokens = self.train_writer.total_tokens_written
                tok_diff = cur_tokens - last_print_tokens
                dt = max(now - last_print_t, 1e-5)
                tok_per_sec = tok_diff / dt
                pct = min(100.0, (cur_tokens / max(target_total_tokens, 1)) * 100)
                shards_created = len(self.train_writer.written_shards)
                sys.stdout.write(
                    f"\r  ⚡ [{self.domain.upper()}] Ingested: {self.documents_seen:,} docs | "
                    f"Train: {cur_tokens:,}/{target_total_tokens:,} ({pct:.1f}%) | "
                    f"Val: {self.split_tokens['val']:,} | Test: {self.split_tokens['test']:,} | "
                    f"Shards: {shards_created} | Speed: {tok_per_sec:,.0f} tok/s   "
                )
                sys.stdout.flush()
                last_print_t = now
                last_print_tokens = cur_tokens

        # Flush any remaining documents in batch buffer
        if batch_docs:
            self._flush_tokenization_batch(batch_docs, thresh_train, thresh_val, eos_id)
            batch_docs = []

        # Clear carriage return line
        sys.stdout.write("\n")
        sys.stdout.flush()

        # Close all shard writers
        train_shards = self.train_writer.close()
        val_shards = self.val_writer.close()
        test_shards = self.test_writer.close()
        all_shards = train_shards + val_shards + test_shards
        total_tokens = sum(s["tokens"] for s in all_shards)

        return {
            "domain": self.domain,
            "documents_seen": self.documents_seen,
            "documents_kept": self.documents_kept,
            "documents_filtered": self.documents_filtered,
            "dedup_stats": self.deduplicator.statistics,
            "decontam_stats": self.decontaminator.statistics if self.decontaminator else {},
            "total_tokens": total_tokens,
            "train_tokens": sum(s["tokens"] for s in train_shards),
            "val_tokens": sum(s["tokens"] for s in val_shards),
            "test_tokens": sum(s["tokens"] for s in test_shards),
            "total_shards": len(all_shards),
            "train_shards": len(train_shards),
            "val_shards": len(val_shards),
            "test_shards": len(test_shards),
            "shards": all_shards,
        }

    def _flush_tokenization_batch(
        self,
        batch_docs: List[Tuple[str, int]],
        thresh_train: int,
        thresh_val: int,
        eos_id: int,
    ) -> None:
        """
        Encode a batch of clean documents in parallel using multi-core Rust Rayon and route to writers.
        """
        if not batch_docs:
            return

        texts = [doc[0] for doc in batch_docs]

        # Multi-core Rust Rayon batch tokenization
        if hasattr(self.tokenizer, "encode_batch"):
            encoded_batches = self.tokenizer.encode_batch(texts)
        elif hasattr(self.tokenizer, "encode"):
            encoded_batches = [self.tokenizer.encode(t) for t in texts]
        else:
            encoded_batches = [[hash(w) % 32000 for w in t.split()] for t in texts]

        # Route tokenized documents into train/val/test writers
        for (text, doc_hash_int), token_ids in zip(batch_docs, encoded_batches):
            if not token_ids:
                continue

            # Append EOS boundary token
            token_ids = list(token_ids)
            token_ids.append(eos_id)

            if doc_hash_int < thresh_train:
                self.train_writer.add_tokens(token_ids)
                self.split_tokens["train"] += len(token_ids)
            elif doc_hash_int < thresh_val:
                self.val_writer.add_tokens(token_ids)
                self.split_tokens["val"] += len(token_ids)
            else:
                self.test_writer.add_tokens(token_ids)
                self.split_tokens["test"] += len(token_ids)
