"""
PolynomialScheduler module implementing Polynomial Decay Learning Rate schedule.
"""

from typing import List, Optional, Union
import torch
from torch.optim import Optimizer

from llm.optimizer.adamw import GPTAdamW
from .base_scheduler import BaseScheduler
from .config import SchedulerConfig


class PolynomialScheduler(BaseScheduler):
    """
    Polynomial Decay Learning Rate Scheduler.
    
    Polynomial decay formula:
        lr(t) = min_lr + (base_lr - min_lr) * (1 - (t - T_warmup) / (T_total - T_warmup))^power
    """

    def __init__(
        self,
        optimizer: Union[Optimizer, GPTAdamW],
        max_learning_rate: float = 3e-4,
        min_learning_rate: float = 3e-5,
        warmup_steps: int = 2000,
        total_training_steps: int = 100000,
        power: float = 1.0,
        config: Optional[SchedulerConfig] = None,
        last_step: int = 0,
    ) -> None:
        """
        Initialize PolynomialScheduler.
        
        Args:
            optimizer: PyTorch Optimizer or GPTAdamW instance.
            max_learning_rate: Peak maximum learning rate float (default: 3e-4).
            min_learning_rate: Floor minimum learning rate float (default: 3e-5).
            warmup_steps: Warmup step count integer (default: 2000).
            total_training_steps: Total step count integer (default: 100000).
            power: Exponent power float (default: 1.0).
            config: Optional SchedulerConfig instance.
            last_step: Initial step integer (default: 0).
        """
        if config is None:
            config = SchedulerConfig(
                strategy="polynomial",
                max_learning_rate=max_learning_rate,
                min_learning_rate=min_learning_rate,
                warmup_steps=warmup_steps,
                total_training_steps=total_training_steps,
                power=power,
            )
        super().__init__(optimizer=optimizer, config=config, last_step=last_step)
        self.max_lr = config.max_learning_rate
        self.min_lr = config.min_learning_rate
        self.warmup_steps = config.warmup_steps
        self.total_steps = config.total_training_steps
        self.power = config.power

    def get_lr(self) -> List[float]:
        """Compute polynomial decayed learning rates."""
        t = self.last_step

        # 1. Warmup Phase
        if t <= self.warmup_steps and self.warmup_steps > 0:
            factor = float(t) / float(self.warmup_steps)
            return [self.min_lr + (base_lr - self.min_lr) * factor for base_lr in self.base_lrs]

        # 2. Minimum Floor Phase
        if t >= self.total_steps:
            return [self.min_lr for _ in self.base_lrs]

        # 3. Polynomial Decay Phase
        ratio = float(t - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
        factor = (1.0 - ratio) ** self.power
        return [self.min_lr + (base_lr - self.min_lr) * factor for base_lr in self.base_lrs]
