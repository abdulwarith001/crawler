"""
OptimizerBenchmark profiler for measuring GPTAdamW step latency, throughput, and memory.
"""

import time
from typing import Dict, Union
import torch

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from .adamw import GPTAdamW


class OptimizerBenchmark:
    """
    Performance throughput and latency profiler for GPTAdamW optimizer steps and gradient clipping.
    """

    @staticmethod
    def run(
        preset_name: str = "tiny",
        batch_size: int = 4,
        context_length: int = 16,
        num_steps: int = 100,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.1,
        max_grad_norm: float = 1.0,
    ) -> Dict[str, Union[int, float, str]]:
        """
        Run optimizer forward, backward, gradient clipping, and step benchmark.
        """
        model_config = get_preset(preset_name, context_length=context_length)
        model = GPTModel(model_config)
        loss_fn = GPTCrossEntropyLoss(model_config)

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
        model = model.to(device)
        loss_fn = loss_fn.to(device)

        optimizer = GPTAdamW(
            model=model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
        )

        dummy_input = torch.randint(0, model_config.vocab_size, (batch_size, context_length), dtype=torch.long, device=device)
        dummy_target = torch.randint(0, model_config.vocab_size, (batch_size, context_length), dtype=torch.long, device=device)

        # Warmup iteration
        optimizer.zero_grad()
        logits = model(dummy_input)
        loss = loss_fn(logits, dummy_target)
        loss.backward()
        _ = optimizer.clip_gradients()
        optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()
        clip_times = []

        for _ in range(num_steps):
            optimizer.zero_grad(set_to_none=True)
            logits = model(dummy_input)
            loss = loss_fn(logits, dummy_target)
            loss.backward()

            clip_start = time.perf_counter()
            _ = optimizer.clip_gradients()
            clip_times.append(time.perf_counter() - clip_start)

            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed_time = time.perf_counter() - start_time

        steps_per_sec = num_steps / elapsed_time
        total_params = model.num_parameters
        params_per_sec = (total_params * num_steps) / elapsed_time
        avg_step_latency_ms = (elapsed_time / num_steps) * 1000
        avg_clip_latency_ms = (sum(clip_times) / len(clip_times)) * 1000

        return {
            "device": str(device),
            "steps_processed": num_steps,
            "total_parameters": total_params,
            "elapsed_seconds": round(elapsed_time, 4),
            "steps_per_second": round(steps_per_sec, 2),
            "parameters_processed_per_sec": round(params_per_sec, 2),
            "avg_step_latency_ms": round(avg_step_latency_ms, 2),
            "avg_clip_latency_ms": round(avg_clip_latency_ms, 2),
        }
