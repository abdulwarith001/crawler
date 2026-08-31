"""
CosineScheduler module implementing Linear Warmup + Cosine Decay Learning Rate schedule.
"""

import math
from typing import List, Optional, Union
import torch
from torch.optim import Optimizer

from llm.optimizer.adamw import GPTAdamW
from .base_scheduler import BaseScheduler
from .config import SchedulerConfig


class WarmupCosineScheduler(BaseScheduler):
    """
    Linear Warmup + Cosine Decay Learning Rate Scheduler (Standard GPT-2 / Llama Schedule).
    
    1. Linear Warmup (step t <= T_warmup):
       lr(t) = min_lr + (max_lr - min_lr) * (t / T_warmup)
       
    2. Cosine Decay (T_warmup < step t <= T_total):
       decay_ratio = (t - T_warmup) / (T_total - T_warmup)
       coeff = 0.5 * (1.0 + cos(pi * decay_ratio))
       lr(t) = min_lr + (max_lr - min_lr) * coeff
       
    3. Minimum Floor (step t > T_total):
       lr(t) = min_lr
    """

    def __init__(
        self,
        optimizer: Union[Optimizer, GPTAdamW],
        max_learning_rate: float = 3e-4,
        min_learning_rate: float = 3e-5,
        warmup_steps: int = 2000,
        total_training_steps: int = 100000,
        config: Optional[SchedulerConfig] = None,
        last_step: int = 0,
    ) -> None:
        """
        Initialize WarmupCosineScheduler.
        
        Args:
            optimizer: PyTorch Optimizer or GPTAdamW instance.
            max_learning_rate: Peak maximum learning rate float (default: 3e-4).
            min_learning_rate: Floor minimum learning rate float (default: 3e-5).
            warmup_steps: Warmup step count integer (default: 2000).
            total_training_steps: Total step count integer (default: 100000).
            config: Optional SchedulerConfig instance.
            last_step: Initial step integer (default: 0).
        """
        if isinstance(max_learning_rate, SchedulerConfig):
            config = max_learning_rate
        elif config is None:
            config = SchedulerConfig(
                strategy="warmup_cosine",
                max_learning_rate=max_learning_rate,
                min_learning_rate=min_learning_rate,
                warmup_steps=warmup_steps,
                total_training_steps=total_training_steps,
            )
        super().__init__(optimizer=optimizer, config=config, last_step=last_step)
        self.max_lr = config.max_learning_rate
        self.min_lr = config.min_learning_rate
        self.warmup_steps = config.warmup_steps
        self.total_steps = config.total_training_steps

    def get_lr(self) -> List[float]:
        """Compute warmed up / cosine decayed learning rates for current step."""
        t = self.last_step

        # 1. Linear Warmup Phase
        if t <= self.warmup_steps and self.warmup_steps > 0:
            factor = float(t) / float(self.warmup_steps)
            return [self.min_lr + (base_lr - self.min_lr) * factor for base_lr in self.base_lrs]

        # 2. Minimum Floor Phase (after total_steps)
        if t >= self.total_steps:
            return [self.min_lr for _ in self.base_lrs]

        # 3. Cosine Decay Phase
        decay_ratio = float(t - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return [self.min_lr + (base_lr - self.min_lr) * coeff for base_lr in self.base_lrs]
