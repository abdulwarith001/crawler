"""
WarmupScheduler module implementing linear learning rate warmup.
"""

from typing import List, Optional, Union
import torch
from torch.optim import Optimizer

from llm.optimizer.adamw import GPTAdamW
from .base_scheduler import BaseScheduler
from .config import SchedulerConfig


class WarmupScheduler(BaseScheduler):
    """
    Linear Learning Rate Warmup Scheduler.
    
    Ramps learning rate linearly from min_learning_rate to base_lr over warmup_steps:
        For step t <= T_warmup:
            lr(t) = min_lr + (base_lr - min_lr) * (t / T_warmup)
        For step t > T_warmup:
            lr(t) = base_lr
    """

    def __init__(
        self,
        optimizer: Union[Optimizer, GPTAdamW],
        warmup_steps: int = 2000,
        min_learning_rate: float = 0.0,
        config: Optional[SchedulerConfig] = None,
        last_step: int = 0,
    ) -> None:
        """
        Initialize WarmupScheduler.
        
        Args:
            optimizer: PyTorch Optimizer or GPTAdamW instance.
            warmup_steps: Number of linear warmup steps integer (default: 2000).
            min_learning_rate: Initial minimum floor learning rate float (default: 0.0).
            config: Optional SchedulerConfig instance.
            last_step: Initial step integer (default: 0).
        """
        if config is None:
            config = SchedulerConfig(
                strategy="warmup",
                warmup_steps=warmup_steps,
                min_learning_rate=min_learning_rate,
            )
        super().__init__(optimizer=optimizer, config=config, last_step=last_step)
        self.warmup_steps = config.warmup_steps
        self.min_lr = config.min_learning_rate

    def get_lr(self) -> List[float]:
        """Compute linearly warmed up learning rates."""
        if self.warmup_steps <= 0 or self.last_step >= self.warmup_steps:
            return list(self.base_lrs)

        factor = float(self.last_step) / float(self.warmup_steps)
        return [self.min_lr + (base_lr - self.min_lr) * factor for base_lr in self.base_lrs]
