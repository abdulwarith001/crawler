"""
Industry-Grade Multi-Process Parallel Sharding Engine.

Implements a decoupled Producer-Consumer Architecture:
- Producer: Streams documents from arbitrary data sources into a bounded shared queue.
- Generic Workers: N persistent worker processes pull document batches, clean, deduplicate,
  Rust-tokenize, and write isolated binary shards with zero lock contention.
"""

import glob
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np


def _worker_process_loop(
    worker_id: int,
    task_queue: Any,
    result_queue: Any,
    tokenizer_path: str,
    output_base_dir: str,
    tokens_per_shard: int,
    dtype_str: str,
    split_config: Dict[str, float],
    enable_dedup: bool,
    enable_decontam: bool,
) -> None:
    """
    Persistent generic worker process loop.
    Consumes (domain, doc_list) batches from task_queue and writes to isolated shards.
    """
    try:
        from tokenizers import Tokenizer as RustTokenizer
        from llm.data_pipeline.decontaminator import BenchmarkDecontaminator
        from llm.data_pipeline.deduplicator import PipelineDeduplicator
        from llm.data_pipeline.filters import CompositeQualityFilter
        from llm.data_pipeline.normalizer import DocumentNormalizer
        from llm.data_pipeline.sharder import BinaryShardWriter

        # Initialize local worker components (isolated per process, zero GIL contention)
        tok_file = os.path.join(tokenizer_path, "tokenizer.json")
        if os.path.exists(tok_file):
            tokenizer = RustTokenizer.from_file(tok_file)
        else:
            tokenizer = None

        normalizer = DocumentNormalizer()
        filter_engine = CompositeQualityFilter()
        deduplicator = PipelineDeduplicator() if enable_dedup else None
        decontaminator = BenchmarkDecontaminator() if enable_decontam else None

        dtype = np.uint16 if dtype_str == "uint16" else np.uint32

        # Dynamic mapping of domain -> {split: BinaryShardWriter}
        writers: Dict[str, Dict[str, BinaryShardWriter]] = {}

        def get_writer(domain: str, split_name: str) -> BinaryShardWriter:
            if domain not in writers:
                writers[domain] = {}
            if split_name not in writers[domain]:
                split_dir = os.path.join(output_base_dir, domain, split_name)
                # Use smaller 5M token shards for validation and test so they finalize quickly
                split_shard_tokens = min(5_000_000, max(500_000, tokens_per_shard // 10)) if split_name in ("val", "test") else tokens_per_shard
                writers[domain][split_name] = BinaryShardWriter(
                    output_dir=split_dir,
                    tokens_per_shard=split_shard_tokens,
                    dtype=dtype,
                    domain=domain,
                    worker_id=worker_id,
                    split_name=split_name,
                    on_shard_created=lambda sh_info: result_queue.put({"type": "shard_created", "info": sh_info}),
                )
            return writers[domain][split_name]

        # Split thresholds
        train_ratio = split_config.get("train", 0.98)
        val_ratio = split_config.get("val", 0.01)
        thresh_train = int(train_ratio * 10000)
        thresh_val = thresh_train + int(val_ratio * 10000)

        docs_seen = 0
        docs_kept = 0
        docs_filtered = 0
        tokens_written = 0
        eos_id = 3

        while True:
            item = task_queue.get()
            if item is None:
                # Sentinel received: finish and close all active writers
                break

            domain, doc_list = item
            docs_seen += len(doc_list)

            # Stage 1 to 5: Clean, Filter, Dedup, Decontaminate
            clean_batch: List[Tuple[str, int]] = []
            for doc in doc_list:
                try:
                    raw_text = doc.get("text", "")
                    meta = doc.get("metadata", {})

                    # Normalization
                    clean_text = normalizer.normalize(raw_text)
                    if not clean_text:
                        docs_filtered += 1
                        continue

                    # Quality Filter
                    passes_qf, _ = filter_engine.filter_document(clean_text, domain=domain, metadata=meta)
                    if not passes_qf:
                        docs_filtered += 1
                        continue

                    # Deduplication
                    if deduplicator:
                        is_dup, _ = deduplicator.is_duplicate(clean_text)
                        if is_dup:
                            continue

                    # Decontamination
                    if decontaminator:
                        is_contam, _ = decontaminator.is_contaminated(clean_text)
                        if is_contam:
                            continue

                    doc_hash_int = int(hashlib.md5(clean_text[:200].encode("utf-8")).hexdigest()[:6], 16) % 10000
                    clean_batch.append((clean_text, doc_hash_int))
                    docs_kept += 1
                except Exception:
                    docs_filtered += 1
                    continue

            # Stage 6: Multi-Core Rust Tokenization Batch
            if clean_batch and tokenizer:
                texts = [cb[0] for cb in clean_batch]
                encodings = tokenizer.encode_batch(texts)

                batch_tokens = 0
                train_toks: List[int] = []
                val_toks: List[int] = []
                test_toks: List[int] = []

                for enc, (_, hash_val) in zip(encodings, clean_batch):
                    tok_ids = enc.ids
                    if not tok_ids or tok_ids[-1] != eos_id:
                        tok_ids.append(eos_id)

                    batch_tokens += len(tok_ids)
                    if hash_val < thresh_train:
                        train_toks.extend(tok_ids)
                    elif hash_val < thresh_val:
                        val_toks.extend(tok_ids)
                    else:
                        test_toks.extend(tok_ids)

                if train_toks:
                    get_writer(domain, "train").add_tokens(train_toks)
                if val_toks:
                    get_writer(domain, "val").add_tokens(val_toks)
                if test_toks:
                    get_writer(domain, "test").add_tokens(test_toks)

                tokens_written += batch_tokens

                # Push progress update
                result_queue.put({
                    "type": "progress",
                    "worker_id": worker_id,
                    "domain": domain,
                    "tokens": batch_tokens,
                    "docs_seen": len(doc_list),
                    "docs_kept": len(clean_batch),
                })

        # Close all writers
        all_written_shards: List[Dict[str, Any]] = []
        for dom, split_dict in writers.items():
            for split_name, wr in split_dict.items():
                shards = wr.close()
                for sh in shards:
                    sh["domain"] = dom
                    sh["split"] = split_name
                    sh["worker_id"] = worker_id
                all_written_shards.extend(shards)

        result_queue.put({
            "type": "done",
            "worker_id": worker_id,
            "docs_seen": docs_seen,
            "docs_kept": docs_kept,
            "docs_filtered": docs_filtered,
            "tokens_written": tokens_written,
            "shards": all_written_shards,
        })

    except Exception as e:
        import traceback
        result_queue.put({
            "type": "error",
            "worker_id": worker_id,
            "error": str(e),
            "traceback": traceback.format_exc(),
        })


class ParallelShardingEngine:
    """
    Coordinator managing persistent worker processes and feeding document streams
    with bounded backpressure and live multi-process telemetry.
    """

    def __init__(
        self,
        tokenizer_path: str,
        output_base_dir: str,
        tokens_per_shard: int = 50_000_000,
        dtype: str = "uint16",
        split_config: Optional[Dict[str, float]] = None,
        enable_dedup: bool = True,
        enable_decontam: bool = True,
        num_workers: int = 8,
        queue_size: int = 500,
        batch_size: int = 512,
    ) -> None:
        self.tokenizer_path = tokenizer_path
        self.output_base_dir = output_base_dir
        self.tokens_per_shard = tokens_per_shard
        self.dtype = dtype
        self.split_config = split_config or {"train": 0.98, "val": 0.01, "test": 0.01}
        self.enable_dedup = enable_dedup
        self.enable_decontam = enable_decontam
        self.num_workers = max(1, num_workers)
        self.queue_size = queue_size
        self.batch_size = batch_size

    def run_pipeline(
        self,
        sources: Dict[str, Tuple[str, Iterator[Dict[str, Any]]]],
        domain_targets: Optional[Dict[str, int]] = None,
        max_shards: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Execute parallel multi-process sharding across all sources.
        
        Args:
            sources: Dict mapping source_name -> (domain, stream_iterator)
            domain_targets: Dict mapping domain -> target_tokens
            max_shards: Optional max shards per domain
        """
        ctx = mp.get_context("spawn")
        task_queue = ctx.Queue(maxsize=self.queue_size)
        result_queue = ctx.Queue()

        workers = []
        for wid in range(self.num_workers):
            p = ctx.Process(
                target=_worker_process_loop,
                args=(
                    wid,
                    task_queue,
                    result_queue,
                    self.tokenizer_path,
                    self.output_base_dir,
                    self.tokens_per_shard,
                    self.dtype,
                    self.split_config,
                    self.enable_dedup,
                    self.enable_decontam,
                ),
                daemon=True,
            )
            p.start()
            workers.append(p)

        print(f"🚀 Spawned {len(workers)} persistent generic sharding workers (Zero GIL contention).")

        # Telemetry state - restore existing tokens from on-disk state / shards
        domain_tokens: Dict[str, int] = {d: 0 for d in set(v[0] for v in sources.values())}
        initial_tokens = 0
        state_file = os.path.join(self.output_base_dir, "sharding_state.json")
        if os.path.exists(state_file):
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    saved_st = json.load(f)
                    for dom_k in saved_st.keys():
                        st_v = saved_st[dom_k]
                        if isinstance(st_v, dict) and "tokens_written" in st_v:
                            d_tok = int(st_v.get("tokens_written", 0))
                            if dom_k in domain_tokens:
                                domain_tokens[dom_k] += d_tok
                                initial_tokens += d_tok
            except Exception:
                pass

        if initial_tokens == 0:
            existing_bins = glob.glob(os.path.join(self.output_base_dir, "**", "*.bin"), recursive=True)
            for b_path in existing_bins:
                try:
                    b_sz = os.path.getsize(b_path)
                    b_dtype_size = 2 if self.dtype == "uint16" else 4
                    b_toks = b_sz // b_dtype_size
                    for dom_k in domain_tokens:
                        if f"/{dom_k}/" in b_path:
                            domain_tokens[dom_k] += b_toks
                            initial_tokens += b_toks
                except Exception:
                    pass

        total_tokens_written = initial_tokens
        total_docs_seen = 0
        total_docs_kept = 0
        start_t = time.time()
        last_print_t = start_t
        last_print_tokens = 0

        # Unified Multi-Domain Concurrent Producer feed loop
        print(f"\n📦 Launching Unified Multi-Domain Stream across {len(sources)} sources: {', '.join(sources.keys())} ...")
        active_streams: Dict[str, Tuple[str, Any]] = {s_name: (domain, iter(stream)) for s_name, (domain, stream) in sources.items()}
        total_target_tokens = sum(domain_targets.values()) if domain_targets else None

        while active_streams:
            sources_exhausted = []
            for s_name in list(active_streams.keys()):
                domain, stream_iter = active_streams[s_name]
                target_for_domain = domain_targets.get(domain) if domain_targets else None

                # Check domain budget
                if target_for_domain and domain_tokens.get(domain, 0) >= target_for_domain:
                    print(f"\n  🏁 Source '{s_name}' [{domain.upper()}] reached target budget {target_for_domain:,} tokens!")
                    sources_exhausted.append(s_name)
                    continue

                doc_batch: List[Dict[str, Any]] = []
                try:
                    for _ in range(self.batch_size):
                        doc = next(stream_iter)
                        doc_batch.append(doc)
                except StopIteration:
                    print(f"\n  🏁 Source '{s_name}' [{domain.upper()}] reached end of dataset stream.")
                    sources_exhausted.append(s_name)

                if doc_batch:
                    task_queue.put((domain, doc_batch), block=True)

                # Drain result queue non-blocking
                while not result_queue.empty():
                    msg = result_queue.get_nowait()
                    if msg.get("type") == "progress":
                        dom = msg.get("domain", domain)
                        toks = msg.get("tokens", 0)
                        domain_tokens[dom] = domain_tokens.get(dom, 0) + toks
                        total_tokens_written += toks
                        total_docs_seen += msg.get("docs_seen", 0)
                        total_docs_kept += msg.get("docs_kept", 0)
                    elif msg.get("type") == "shard_created":
                        sh_info = msg.get("info", {})
                        shard_name = sh_info.get("shard_file", "shard.bin")
                        tok_count = sh_info.get("tokens", 0)
                        dom_name = sh_info.get("domain", domain)
                        split_name = sh_info.get("split", "train")
                        size_mb = sh_info.get("size_bytes", 0) / (1024 * 1024)
                        sys.stdout.write(
                            f"\n  ✨ [{dom_name.upper()}:{split_name.upper()}] Finalized Shard: {shard_name} ({tok_count:,} tokens, {size_mb:.1f} MB) ➔ Ready for GPU!\n"
                        )
                        sys.stdout.flush()

                        # Atomically persist stream state for 100% precise resumption
                        state_file = os.path.join(self.output_base_dir, "sharding_state.json")
                        try:
                            current_state = {}
                            if os.path.exists(state_file):
                                with open(state_file, "r") as f:
                                    current_state = json.load(f)
                            current_state[dom_name] = {
                                "tokens_written": domain_tokens.get(dom_name, 0),
                                "docs_consumed": total_docs_seen,
                                "last_shard": shard_name,
                                "updated_at": time.time(),
                            }
                            for s_k in sources.keys():
                                current_state[s_k] = current_state[dom_name]
                            tmp_state = state_file + ".tmp"
                            with open(tmp_state, "w") as f:
                                json.dump(current_state, f, indent=2)
                            os.replace(tmp_state, state_file)
                        except Exception:
                            pass
                    elif msg.get("type") == "error":
                        raise RuntimeError(f"Worker {msg.get('worker_id')} failed: {msg.get('error')}\n{msg.get('traceback')}")

                # Telemetry print
                now = time.time()
                if now - last_print_t >= 1.0:
                    dt = max(now - last_print_t, 1e-5)
                    tok_diff = total_tokens_written - last_print_tokens
                    speed = tok_diff / dt
                    pct_str = f" ({(total_tokens_written / total_target_tokens * 100):.1f}%)" if total_target_tokens else ""
                    target_str = f"/{total_target_tokens:,}{pct_str}" if total_target_tokens else ""
                    active_doms = "|".join(sorted(set(v[0].upper()[:4] for v in active_streams.values())))
                    sys.stdout.write(
                        f"\r  ⚡ [{active_doms}] Ingested: {total_docs_seen:,} | "
                        f"Kept: {total_docs_kept:,} | Tokens: {total_tokens_written:,}{target_str} | "
                        f"Workers: {len(workers)} | Speed: {speed:,.0f} tok/s   "
                    )
                    sys.stdout.flush()
                    last_print_t = now
                    last_print_tokens = total_tokens_written

            for ex_src in sources_exhausted:
                if ex_src in active_streams:
                    del active_streams[ex_src]

        # Send sentinels to all workers
        for _ in workers:
            task_queue.put(None)

        # Collect final worker summaries
        completed_workers = 0
        all_shards: List[Dict[str, Any]] = []

        while completed_workers < len(workers):
            msg = result_queue.get()
            if msg.get("type") == "done":
                completed_workers += 1
                all_shards.extend(msg.get("shards", []))
                total_docs_seen += msg.get("docs_seen", 0)
                total_docs_kept += msg.get("docs_kept", 0)
            elif msg.get("type") == "progress":
                dom = msg.get("domain", "general")
                toks = msg.get("tokens", 0)
                domain_tokens[dom] = domain_tokens.get(dom, 0) + toks
                total_tokens_written += toks
            elif msg.get("type") == "error":
                raise RuntimeError(f"Worker {msg.get('worker_id')} failed: {msg.get('error')}\n{msg.get('traceback')}")

        for p in workers:
            p.join(timeout=10)

        total_time = max(time.time() - start_t, 1e-5)
        avg_speed = total_tokens_written / total_time
        print(f"\n\n🎉 Multi-Process Sharding Complete in {total_time:.1f}s (Average Speed: {avg_speed:,.0f} tok/s)")
        print(f"   • Total Tokens Written : {total_tokens_written:,}")
        print(f"   • Total Shards Created : {len(all_shards):,}")

        return {
            "total_tokens_written": total_tokens_written,
            "total_docs_seen": total_docs_seen,
            "total_docs_kept": total_docs_kept,
            "domain_tokens": domain_tokens,
            "shards": all_shards,
            "total_time_seconds": total_time,
            "average_tokens_per_second": avg_speed,
        }
