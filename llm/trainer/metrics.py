"""
MetricsTracker module for recording training loss, perplexity, throughput, and ETA.
"""

import time
from typing import Any, Dict, Optional
import torch
from .exceptions import InvalidTrainerConfigError


class MetricsTracker:
    """
    Real-time metrics tracker for GPT training runs.
    """

    def __init__(self, total_steps: int = 100000, window_size: int = 50) -> None:
        """
        Initialize MetricsTracker.
        
        Args:
            total_steps: Total training steps integer.
            window_size: Rolling window size for moving average step duration.
        """
        self.total_steps = max(1, total_steps)
        self.start_time = time.perf_counter()
        self.step_start_time = time.perf_counter()
        self.start_step: Optional[int] = None
        self.window_size = window_size
        self._recent_step_durations: list = []

    def set_start_step(self, start_step: int) -> None:
        """Explicitly set initial starting global step for resumed runs."""
        self.start_step = start_step
        self.start_time = time.perf_counter()

    def reset_step_timer(self) -> None:
        """Reset single step latency timer."""
        self.step_start_time = time.perf_counter()

    @staticmethod
    def _format_eta(seconds: float) -> str:
        if seconds <= 0:
            return "0s"
        total_sec = int(seconds)
        hours = total_sec // 3600
        minutes = (total_sec % 3600) // 60
        secs = total_sec % 60
        if hours > 0:
            return f"{hours}h {minutes:02d}m"
        elif minutes > 0:
            return f"{minutes}m {secs:02d}s"
        else:
            return f"{secs}s"

    def compute_metrics(
        self,
        step: int,
        epoch: int,
        train_loss: float,
        learning_rate: float,
        batch_size: int,
        seq_len: int,
        gradient_norm: float = 0.0,
        eval_loss: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Compute step metrics including tokens/sec throughput and ETA.
        
        Args:
            step: Current step integer.
            epoch: Current epoch integer.
            train_loss: Scalar loss float.
            learning_rate: Current learning rate float.
            batch_size: Micro-batch size integer.
            seq_len: Sequence context length integer.
            gradient_norm: Global gradient norm float.
            eval_loss: Optional evaluation loss float.
            
        Returns:
            Dictionary containing metrics.
        """
        if self.start_step is None:
            self.start_step = step

        elapsed_step_time = max(1e-6, time.perf_counter() - self.step_start_time)
        total_elapsed_time = max(1e-6, time.perf_counter() - self.start_time)

        # Track rolling step duration for smooth, accurate ETA
        self._recent_step_durations.append(elapsed_step_time)
        if len(self._recent_step_durations) > self.window_size:
            self._recent_step_durations.pop(0)

        tokens_in_step = batch_size * seq_len
        tokens_per_sec = tokens_in_step / elapsed_step_time
        examples_per_sec = batch_size / elapsed_step_time

        perplexity = float(torch.exp(torch.tensor(min(train_loss, 20.0))).item())
        eval_perplexity = float(torch.exp(torch.tensor(min(eval_loss, 20.0))).item()) if eval_loss is not None else None

        avg_step_time = sum(self._recent_step_durations) / max(1, len(self._recent_step_durations))
        remaining_steps = max(0, self.total_steps - step)
        eta_seconds = remaining_steps * avg_step_time
        eta_str = self._format_eta(eta_seconds)

        return {
            "step": step,
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "eval_loss": round(eval_loss, 4) if eval_loss is not None else None,
            "perplexity": round(perplexity, 2),
            "eval_perplexity": round(eval_perplexity, 2) if eval_perplexity is not None else None,
            "learning_rate": round(learning_rate, 8),
            "gradient_norm": round(gradient_norm, 4),
            "tokens_per_sec": round(tokens_per_sec, 2),
            "elapsed_seconds": round(total_elapsed_time, 2),
            "eta_seconds": round(eta_seconds, 2),
            "eta_str": eta_str,
        }
