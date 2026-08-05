"""
Benchmark and performance profiler module for GPTDataLoader and DevicePrefetcher.
"""

import resource
import sys
import time
from typing import Any, Dict
import torch

from .batch import Batch
from .dataloader import GPTDataLoader
from .prefetcher import DevicePrefetcher


def get_peak_memory_mb() -> float:
    """Return peak RSS memory usage in megabytes."""
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return round(rusage.ru_maxrss / (1024 * 1024), 2)
    else:
        return round(rusage.ru_maxrss / 1024, 2)


class DataLoaderBenchmark:
    """
    Performance profiler measuring DataLoader throughput, latency, and hardware efficiency.
    """

    @staticmethod
    def run_benchmark(
        loader_or_prefetcher: Any,
        num_batches: int = 50,
    ) -> Dict[str, Any]:
        """
        Run throughput benchmark over a specified number of batches.
        
        Args:
            loader_or_prefetcher: GPTDataLoader or DevicePrefetcher instance.
            num_batches: Number of batches to process during benchmark run.
            
        Returns:
            Performance metrics dictionary.
        """
        batches_processed = 0
        total_tokens = 0
        total_samples = 0

        start_time = time.perf_counter()
        latencies_ms = []

        batch_start = time.perf_counter()
        for batch in loader_or_prefetcher:
            batch_end = time.perf_counter()
            latencies_ms.append((batch_end - batch_start) * 1000.0)

            batches_processed += 1
            total_samples += batch.batch_size
            total_tokens += batch.batch_size * batch.sequence_length

            if batches_processed >= num_batches:
                break
            batch_start = time.perf_counter()

        elapsed = max(0.0001, time.perf_counter() - start_time)

        avg_latency_ms = round(sum(latencies_ms) / max(1, len(latencies_ms)), 2)
        batches_per_sec = round(batches_processed / elapsed, 2)
        samples_per_sec = round(total_samples / elapsed, 2)
        tokens_per_sec = round(total_tokens / elapsed, 2)

        peak_mem_mb = get_peak_memory_mb()

        return {
            "num_batches": batches_processed,
            "total_samples": total_samples,
            "total_tokens": total_tokens,
            "elapsed_seconds": round(elapsed, 4),
            "batches_per_second": batches_per_sec,
            "samples_per_second": samples_per_sec,
            "tokens_per_second": tokens_per_sec,
            "average_batch_latency_ms": avg_latency_ms,
            "peak_memory_mb": peak_mem_mb,
        }
