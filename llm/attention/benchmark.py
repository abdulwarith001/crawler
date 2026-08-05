"""
AttentionBenchmark profiler for measuring Multi-Head Causal Self-Attention latency, token throughput, and FLOPs.
"""

import time
from typing import Dict, Union
import torch

from llm.config.model_config import ModelConfig
from .config import AttentionConfig
from .multi_head_attention import CausalSelfAttention


class AttentionBenchmark:
    """
    Performance throughput, latency, and FLOPs profiler for CausalSelfAttention modules.
    """

    @staticmethod
    def run(
        config: Union[ModelConfig, AttentionConfig],
        batch_size: int = 32,
        context_length: int = 512,
        num_batches: int = 100,
    ) -> Dict[str, Union[int, float, str]]:
        """
        Run forward pass throughput benchmark.
        """
        attn = CausalSelfAttention(config)
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
        attn = attn.to(device)

        embedding_dim = attn.embedding_dim

        # Create dummy activation batch (B, L, d_model)
        dummy_batch = torch.randn(batch_size, context_length, embedding_dim, dtype=torch.float32, device=device)

        # Warmup iterations
        for _ in range(10):
            _ = attn(dummy_batch)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        for _ in range(num_batches):
            _ = attn(dummy_batch)

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed_time = time.perf_counter() - start_time

        total_tokens = num_batches * batch_size * context_length
        batches_per_sec = num_batches / elapsed_time
        tokens_per_sec = total_tokens / elapsed_time
        avg_batch_latency_ms = (elapsed_time / num_batches) * 1000

        # Estimate Attention FLOPs per batch: 8 * B * L * d^2 + 4 * B * L^2 * d
        flops_per_batch = (8 * batch_size * context_length * (embedding_dim ** 2)) + (
            4 * batch_size * (context_length ** 2) * embedding_dim
        )
        gflops_per_sec = round((flops_per_batch * batches_per_sec) / 1e9, 2)

        return {
            "device": str(device),
            "batches_processed": num_batches,
            "total_tokens": total_tokens,
            "elapsed_seconds": round(elapsed_time, 4),
            "batches_per_second": round(batches_per_sec, 2),
            "tokens_per_second": round(tokens_per_sec, 2),
            "avg_batch_latency_ms": round(avg_batch_latency_ms, 2),
            "estimated_gflops": gflops_per_sec,
        }
