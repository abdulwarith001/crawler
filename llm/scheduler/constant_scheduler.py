"""
ConstantScheduler module implementing constant learning rate schedule.
"""

from typing import List, Optional, Union
import torch
from torch.optim import Optimizer

from llm.optimizer.adamw import GPTAdamW
from .base_scheduler import BaseScheduler
from .config import SchedulerConfig


class ConstantScheduler(BaseScheduler):
    """
    Constant Learning Rate Scheduler.
    
    Keeps learning rate fixed at initial base_lr across all steps (useful for baseline debugging).
    """

    def __init__(
        self,
        optimizer: Union[Optimizer, GPTAdamW],
        config: Optional[SchedulerConfig] = None,
        last_step: int = 0,
    ) -> None:
        """
        Initialize ConstantScheduler.
        
        Args:
            optimizer: PyTorch Optimizer or GPTAdamW instance.
            config: Optional SchedulerConfig instance.
            last_step: Initial step integer (default: 0).
        """
        if config is None:
            config = SchedulerConfig(strategy="constant")
        super().__init__(optimizer=optimizer, config=config, last_step=last_step)

    def get_lr(self) -> List[float]:
        """Return fixed initial base learning rates."""
        return list(self.base_lrs)
