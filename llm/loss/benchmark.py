"""
LossBenchmark profiler for measuring Cross Entropy Loss execution speed and token throughput.
"""

import time
from typing import Dict, Union
import torch

from .cross_entropy import GPTCrossEntropyLoss


class LossBenchmark:
    """
    Performance throughput and latency profiler for GPTCrossEntropyLoss calculations.
    """

    @staticmethod
    def run(
        vocab_size: int = 32000,
        batch_size: int = 32,
        context_length: int = 512,
        num_batches: int = 100,
        label_smoothing: float = 0.0,
    ) -> Dict[str, Union[int, float, str]]:
        """
        Run loss forward pass throughput benchmark.
        """
        loss_fn = GPTCrossEntropyLoss(label_smoothing=label_smoothing)
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
        loss_fn = loss_fn.to(device)

        dummy_logits = torch.randn(batch_size, context_length, vocab_size, dtype=torch.float32, device=device)
        dummy_targets = torch.randint(0, vocab_size, (batch_size, context_length), dtype=torch.long, device=device)

        # Warmup iterations
        for _ in range(10):
            _ = loss_fn(dummy_logits, dummy_targets)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        for _ in range(num_batches):
            _ = loss_fn(dummy_logits, dummy_targets)

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed_time = time.perf_counter() - start_time

        total_tokens = num_batches * batch_size * (context_length - 1)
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
