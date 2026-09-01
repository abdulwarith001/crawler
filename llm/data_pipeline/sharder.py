"""
ParallelTokenizerSharder (Stages 6 & 7) streaming tokens into dynamic 50M-token binary chunks.
"""

import hashlib
import os
import sys
from typing import Any, Callable, Dict, Iterator, List, Optional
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
    ) -> None:
        self.output_dir = output_dir
        self.tokens_per_shard = tokens_per_shard
        self.dtype = np.dtype(dtype)
        self.domain = domain
        os.makedirs(output_dir, exist_ok=True)

        self.shard_index: int = 0
        self.buffer: List[int] = []
        self.total_tokens_written: int = 0
        self.written_shards: List[Dict[str, Any]] = []

    def add_tokens(self, tokens: List[int]) -> None:
        """Add a sequence of token IDs to the shard buffer."""
        self.buffer.extend(tokens)
        while len(self.buffer) >= self.tokens_per_shard:
            shard_chunk = self.buffer[: self.tokens_per_shard]
            self.buffer = self.buffer[self.tokens_per_shard :]
            self._flush_shard(shard_chunk)

    def _flush_shard(self, token_chunk: List[int]) -> str:
        """Serialize chunk to a .bin file."""
        shard_filename = f"shard_{self.shard_index:05d}.bin"
        shard_path = os.path.join(self.output_dir, shard_filename)

        arr = np.array(token_chunk, dtype=self.dtype)
        arr.tofile(shard_path)

        # Compute SHA256 checksum
        sha256 = hashlib.sha256(arr.tobytes()).hexdigest()
        file_size = os.path.getsize(shard_path)

        self.written_shards.append({
            "shard_file": shard_filename,
            "shard_path": shard_path,
            "tokens": len(token_chunk),
            "size_bytes": file_size,
            "sha256": sha256,
            "shard_index": self.shard_index,
        })

        self.total_tokens_written += len(token_chunk)
        self.shard_index += 1
        return shard_path

    def close(self) -> List[Dict[str, Any]]:
        """Flush any remaining buffered tokens into a final shard."""
        if self.buffer:
            self._flush_shard(self.buffer)
            self.buffer = []
        return self.written_shards


class DataPipelineOrchestrator:
    """
    Full 8-Stage Curation & Sharding Engine.
    """

    def __init__(
        self,
        tokenizer: Any,
        output_dir: str,
        domain: str = "text",
        tokens_per_shard: int = 50000000,
        dtype: str = "uint16",
        enable_dedup: bool = True,
        enable_decontam: bool = True,
        max_shards: Optional[int] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.domain = domain
        self.tokens_per_shard = tokens_per_shard
        self.dtype = np.uint16 if dtype == "uint16" else np.uint32
        self.max_shards = max_shards

        # Pipeline stages
        self.normalizer = DocumentNormalizer()
        self.filter_engine = CompositeQualityFilter()
        self.deduplicator = PipelineDeduplicator(enable_exact=enable_dedup, enable_near=enable_dedup)
        self.decontaminator = BenchmarkDecontaminator() if enable_decontam else None

        self.shard_writer = ShardWriter(
            output_dir=output_dir,
            tokens_per_shard=tokens_per_shard,
            dtype=self.dtype,
            domain=domain,
        )

        # Accounting stats
        self.documents_seen: int = 0
        self.documents_kept: int = 0
        self.documents_filtered: int = 0

        import time
        start_t = time.time()
        last_print_t = start_t
        last_print_tokens = 0

        target_total_tokens = self.tokens_per_shard * (self.max_shards or 1)

        for doc in document_stream:
            if self.max_shards and len(self.shard_writer.written_shards) >= self.max_shards:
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

            # 6. Tokenization
            if hasattr(self.tokenizer, "encode"):
                token_ids = self.tokenizer.encode(clean_text)
            else:
                # Fallback simple whitespace tokenization for testing
                token_ids = [hash(w) % 32000 for w in clean_text.split()]

            if not token_ids:
                continue

            # Append EOS boundary token
            eos_id = getattr(self.tokenizer, "eos_id", 3)
            token_ids.append(eos_id)

            # 7. Sharding
            self.shard_writer.add_tokens(token_ids)
            self.documents_kept += 1

            # Live Progress Display every 2 seconds or 1,000 docs
            now = time.time()
            if now - last_print_t >= 2.0 or self.documents_seen % 1000 == 0:
                cur_tokens = self.shard_writer.total_tokens_written + len(self.shard_writer.buffer)
                tok_diff = cur_tokens - last_print_tokens
                dt = max(now - last_print_t, 1e-5)
                tok_per_sec = tok_diff / dt
                pct = min(100.0, (cur_tokens / max(target_total_tokens, 1)) * 100)
                shards_created = len(self.shard_writer.written_shards)
                sys.stdout.write(
                    f"\r  ⚡ [{self.domain.upper()}] Ingested: {self.documents_seen:,} docs | "
                    f"Tokens: {cur_tokens:,} / {target_total_tokens:,} ({pct:.1f}%) | "
                    f"Shards: {shards_created} | Speed: {tok_per_sec:,.0f} tok/s   "
                )
                sys.stdout.flush()
                last_print_t = now
                last_print_tokens = cur_tokens

        # Clear carriage return line
        sys.stdout.write("\n")
        sys.stdout.flush()

        # Close shard writer
        shards_info = self.shard_writer.close()

        return {
            "domain": self.domain,
            "documents_seen": self.documents_seen,
            "documents_kept": self.documents_kept,
            "documents_filtered": self.documents_filtered,
            "dedup_stats": self.deduplicator.statistics,
            "decontam_stats": self.decontaminator.statistics if self.decontaminator else {},
            "total_tokens": self.shard_writer.total_tokens_written,
            "total_shards": len(shards_info),
            "shards": shards_info,
        }
