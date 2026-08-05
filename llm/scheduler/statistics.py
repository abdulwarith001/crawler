"""
SchedulerStatistics module computing progress percentages, remaining steps, and learning rates.
"""

from typing import Any, Dict
from .base_scheduler import BaseScheduler


class SchedulerStatistics:
    """
    Statistical profiler for Learning Rate Scheduler step progress and state metrics.
    """

    @staticmethod
    def compute(scheduler: BaseScheduler) -> Dict[str, Any]:
        """
        Compute statistical diagnostics for a BaseScheduler instance.
        
        Args:
            scheduler: BaseScheduler instance.
            
        Returns:
            Dictionary containing progress metrics and learning rates.
        """
        current_step = scheduler.last_step
        warmup_steps = scheduler.config.warmup_steps
        total_steps = scheduler.config.total_training_steps

        current_lr = scheduler.get_last_lr()[0] if scheduler.get_last_lr() else scheduler.config.max_learning_rate

        warmup_progress = min(1.0, float(current_step) / float(max(1, warmup_steps))) * 100.0
        training_progress = min(1.0, float(current_step) / float(max(1, total_steps))) * 100.0
        remaining_steps = max(0, total_steps - current_step)

        return {
            "strategy": scheduler.config.strategy,
            "current_step": current_step,
            "current_lr": round(current_lr, 8),
            "max_learning_rate": scheduler.config.max_learning_rate,
            "min_learning_rate": scheduler.config.min_learning_rate,
            "warmup_steps": warmup_steps,
            "total_training_steps": total_steps,
            "warmup_progress_pct": round(warmup_progress, 2),
            "training_progress_pct": round(training_progress, 2),
            "remaining_steps": remaining_steps,
        }
