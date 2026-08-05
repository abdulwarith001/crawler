"""
PositionalBenchmark profiler for measuring positional embedding lookup throughput, latency, and VRAM memory footprint.
"""

import time
from typing import Dict, Union
import torch

from llm.config.model_config import ModelConfig
from .config import PositionalEmbeddingConfig
from .input_embedding import InputEmbedding
from .positional_embedding import LearnedPositionalEmbedding


class PositionalBenchmark:
    """
    Performance throughput and latency profiler for LearnedPositionalEmbedding & InputEmbedding modules.
    """

    @staticmethod
    def run(
        config: Union[ModelConfig, PositionalEmbeddingConfig],
        batch_size: int = 32,
        context_length: int = 512,
        num_batches: int = 100,
        init_scheme: str = "normal",
    ) -> Dict[str, Union[int, float, str]]:
        """
        Run forward pass throughput benchmark.
        """
        input_embedding = InputEmbedding(config, init_scheme=init_scheme)
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
        input_embedding = input_embedding.to(device)

        vocab_size = config.vocab_size if hasattr(config, "vocab_size") else 32000

        # Create dummy batch (B, L)
        dummy_batch = torch.randint(0, vocab_size, (batch_size, context_length), dtype=torch.long, device=device)

        # Warmup iterations
        for _ in range(10):
            _ = input_embedding(dummy_batch)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        for _ in range(num_batches):
            _ = input_embedding(dummy_batch)

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed_time = time.perf_counter() - start_time

        total_tokens = num_batches * batch_size * context_length
        batches_per_sec = num_batches / elapsed_time
        tokens_per_sec = total_tokens / elapsed_time
        avg_batch_latency_ms = (elapsed_time / num_batches) * 1000

        return {
            "device": str(device),
            "batches_processed": num_batches,
            "total_tokens": total_tokens,
            "elapsed_seconds": round(elapsed_time, 4),
            "batches_per_second": round(batches_per_sec, 2),
            "tokens_per_second": round(tokens_per_sec, 2),
            "avg_batch_latency_ms": round(avg_batch_latency_ms, 2),
        }
