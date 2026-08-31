"""
WSDScheduler module implementing Warmup-Stable-Decay Learning Rate schedule.
"""

import math
from typing import List, Optional, Union
import torch
from torch.optim import Optimizer

from llm.optimizer.adamw import GPTAdamW
from .base_scheduler import BaseScheduler
from .config import SchedulerConfig
from .exceptions import InvalidSchedulerError


class WSDScheduler(BaseScheduler):
    """
    Warmup-Stable-Decay (WSD) Learning Rate Scheduler.
    
    Standard modern LLM pre-training schedule (DeepSeek / MiniCPM / Llama 3 style):
    
    1. Linear Warmup Phase (t <= T_warmup):
       lr(t) = min_lr + (max_lr - min_lr) * (t / T_warmup)
       
    2. Stable (Constant) Phase (T_warmup < t <= T_stable_end):
       lr(t) = max_lr
       
    3. Decay Phase (T_stable_end < t <= T_total):
       decay_ratio = (t - T_stable_end) / (T_total - T_stable_end)
       coeff = 0.5 * (1.0 + cos(pi * decay_ratio))
       lr(t) = min_lr + (max_lr - min_lr) * coeff
       
    4. Floor Phase (t > T_total):
       lr(t) = min_lr
    """

    def __init__(
        self,
        optimizer: Union[Optimizer, GPTAdamW],
        max_learning_rate: float = 3e-4,
        min_learning_rate: float = 3e-5,
        warmup_steps: int = 2000,
        stable_steps: Optional[int] = None,
        total_training_steps: int = 100000,
        decay_ratio: float = 0.15,
        config: Optional[SchedulerConfig] = None,
        last_step: int = 0,
    ) -> None:
        """
        Initialize WSDScheduler.
        
        Args:
            optimizer: PyTorch Optimizer or GPTAdamW instance.
            max_learning_rate: Peak maximum learning rate float (default: 3e-4).
            min_learning_rate: Floor minimum learning rate float (default: 3e-5).
            warmup_steps: Warmup step count integer (default: 2000).
            stable_steps: Number of steps in stable phase (default: calculated from total - warmup - decay).
            total_training_steps: Total step count integer (default: 100000).
            decay_ratio: Fraction of total steps dedicated to the final decay phase (default: 0.15 = 15%).
            config: Optional SchedulerConfig instance.
            last_step: Initial step integer (default: 0).
        """
        if isinstance(max_learning_rate, SchedulerConfig):
            config = max_learning_rate
        elif config is None:
            config = SchedulerConfig(
                strategy="wsd",
                max_learning_rate=max_learning_rate,
                min_learning_rate=min_learning_rate,
                warmup_steps=warmup_steps,
                total_training_steps=total_training_steps,
                decay_ratio=decay_ratio,
            )
        super().__init__(optimizer=optimizer, config=config, last_step=last_step)

        self.total_steps = self.config.total_training_steps
        self.warmup_steps = self.config.warmup_steps

        # Calculate decay phase start
        ratio = getattr(self.config, "decay_ratio", decay_ratio)
        if stable_steps is not None:
            self.decay_start_step = min(self.total_steps, self.warmup_steps + stable_steps)
        else:
            decay_steps = int(self.total_steps * ratio)
            self.decay_start_step = max(self.warmup_steps, self.total_steps - decay_steps)

        if self.decay_start_step < self.warmup_steps:
            raise InvalidSchedulerError(
                f"decay_start_step ({self.decay_start_step}) cannot be less than warmup_steps ({self.warmup_steps})"
            )

    def get_lr(self) -> List[float]:
        """Compute WSD learning rates for all parameter groups at current step."""
        current_lr = self.calculate_lr(self.last_step)
        # Scale each parameter group relative to max_learning_rate
        max_lr = self.config.max_learning_rate
        ratio = current_lr / max_lr if max_lr > 0 else 1.0
        return [base_lr * ratio for base_lr in self.base_lrs]

    def calculate_lr(self, step: int) -> float:
        """
        Calculate learning rate scalar for the given global step integer.
        
        Args:
            step: Current training step integer t.
            
        Returns:
            Calculated learning rate float lr(t).
        """
        max_lr = self.config.max_learning_rate
        min_lr = self.config.min_learning_rate

        # 1. Linear Warmup Phase
        if step <= self.warmup_steps:
            if self.warmup_steps == 0:
                return max_lr
            return min_lr + (max_lr - min_lr) * (step / self.warmup_steps)

        # 2. Stable (Constant Max LR) Phase
        if step <= self.decay_start_step:
            return max_lr

        # 3. Cosine Decay Phase
        if step <= self.total_steps:
            decay_duration = self.total_steps - self.decay_start_step
            if decay_duration <= 0:
                return min_lr
            progress = (step - self.decay_start_step) / decay_duration
            coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr + (max_lr - min_lr) * coeff

        # 4. Floor Phase
        return min_lr
