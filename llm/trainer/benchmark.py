"""
TrainerBenchmark profiler for executing dry-run training iterations and measuring hardware throughput.
"""

import time
from typing import Dict, Union
import torch

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.optimizer.adamw import GPTAdamW
from llm.scheduler.scheduler_factory import SchedulerFactory
from .config import TrainerConfig
from .training_loop import TrainingLoop


class TrainerBenchmark:
    """
    Dry-run and step latency profiler for GPT training pipeline.
    """

    @staticmethod
    def run_dry_run(
        preset_name: str = "tiny",
        batch_size: int = 4,
        context_length: int = 16,
        gradient_accumulation_steps: int = 1,
    ) -> Dict[str, Union[int, float, str]]:
        """
        Execute single-step dry-run forward, loss, backward, clip, and optimizer step pass.
        
        Args:
            preset_name: Architecture preset ('tiny', 'small', etc.).
            batch_size: Micro-batch size integer.
            context_length: Sequence context length integer.
            gradient_accumulation_steps: Gradient accumulation steps.
            
        Returns:
            Dictionary containing dry-run execution metrics.
        """
        model_config = get_preset(preset_name, context_length=context_length)
        trainer_config = TrainerConfig(
            batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )

        model = GPTModel(model_config).to(device)
        loss_fn = GPTCrossEntropyLoss(model_config).to(device)
        optimizer = GPTAdamW(model=model, learning_rate=3e-4)
        scheduler = SchedulerFactory.create(optimizer=optimizer, strategy="warmup_cosine")

        loop = TrainingLoop(trainer_config, device=device)

        dummy_input = torch.randint(0, model_config.vocab_size, (batch_size, context_length), dtype=torch.long, device=device)
        dummy_target = torch.randint(0, model_config.vocab_size, (batch_size, context_length), dtype=torch.long, device=device)
        batch = (dummy_input, dummy_target)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        loss_val, grad_norm, _ = loop.train_step(
            model=model,
            batch=batch,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            accum_step=0,
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed_time = time.perf_counter() - start_time

        tokens_processed = batch_size * context_length
        tokens_per_sec = tokens_processed / max(1e-6, elapsed_time)

        return {
            "device": str(device),
            "preset_name": preset_name,
            "tokens_processed": tokens_processed,
            "dry_run_loss": round(loss_val, 4),
            "gradient_norm": round(grad_norm, 4),
            "elapsed_seconds": round(elapsed_time, 4),
            "tokens_per_second": round(tokens_per_sec, 2),
            "dry_run_success": True,
        }

    @staticmethod
    def estimate_flops_per_token(model_config) -> int:
        """
        Estimate FLOPs per token for forward + backward passes.
        Standard formula: 6 * N + 12 * L * h_q * d_k * L_ctx
        """
        params_info = model_config.estimate_parameters()
        n_params = params_info["total_parameters"]
        l_layers = model_config.num_layers
        h_q = model_config.num_heads
        d_k = model_config.head_dim
        l_ctx = model_config.context_length
        # 6 FLOPs per parameter per token + attention FLOPs
        flops_per_token = 6 * n_params + 12 * l_layers * h_q * d_k * l_ctx
        return flops_per_token

    @staticmethod
    def calculate_mfu(
        model_config,
        tokens_per_second: float,
        peak_flops_per_gpu: float = 989e12,  # H100 SXM5 BF16 peak ~989 TFLOPs
        world_size: int = 1,
    ) -> float:
        """
        Calculate Model FLOPs Utilization (MFU) percentage (0.0 to 1.0).
        
        Args:
            model_config: ModelConfig instance.
            tokens_per_second: Measured token throughput per second across the cluster.
            peak_flops_per_gpu: Theoretical peak FLOPs per second for target GPU hardware.
            world_size: Number of GPUs in the cluster.
            
        Returns:
            MFU float (e.g. 0.45 for 45% MFU).
        """
        flops_per_token = TrainerBenchmark.estimate_flops_per_token(model_config)
        actual_flops_per_sec = tokens_per_second * flops_per_token
        total_peak_flops = peak_flops_per_gpu * world_size
        return round(actual_flops_per_sec / total_peak_flops, 4) if total_peak_flops > 0 else 0.0
