"""
SchedulerBenchmark profiler for measuring high-speed O(1) learning rate scheduler update throughput.
"""

import time
from typing import Dict, Union
import torch
from torch.optim import SGD

from .scheduler_factory import SchedulerFactory


class SchedulerBenchmark:
    """
    Performance throughput and latency profiler for 1,000,000 scheduler.step() updates.
    """

    @staticmethod
    def run(
        strategy: str = "warmup_cosine",
        num_steps: int = 1000000,
        max_lr: float = 3e-4,
        min_lr: float = 3e-5,
        warmup_steps: int = 2000,
    ) -> Dict[str, Union[int, float, str]]:
        """
        Run 1,000,000 O(1) step benchmark.
        """
        # Create lightweight dummy parameter tensor and optimizer
        dummy_param = torch.nn.Parameter(torch.zeros(1))
        optimizer = SGD([dummy_param], lr=max_lr)

        scheduler = SchedulerFactory.create(
            optimizer=optimizer,
            strategy=strategy,
            max_learning_rate=max_lr,
            min_learning_rate=min_lr,
            warmup_steps=warmup_steps,
            total_training_steps=num_steps,
        )

        start_time = time.perf_counter()

        for _ in range(num_steps):
            _ = scheduler.step()

        elapsed_time = time.perf_counter() - start_time

        steps_per_sec = num_steps / elapsed_time
        avg_step_latency_ns = (elapsed_time / num_steps) * 1e9
        avg_step_latency_us = (elapsed_time / num_steps) * 1e6

        return {
            "strategy": strategy,
            "total_steps": num_steps,
            "elapsed_seconds": round(elapsed_time, 4),
            "steps_per_second": round(steps_per_sec, 2),
            "avg_step_latency_ns": round(avg_step_latency_ns, 2),
            "avg_step_latency_us": round(avg_step_latency_us, 4),
        }
