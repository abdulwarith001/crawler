"""
BaseScheduler abstract interface for all custom Learning Rate Scheduler strategies.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
import torch
from torch.optim import Optimizer

from llm.optimizer.adamw import GPTAdamW
from .config import SchedulerConfig
from .exceptions import InvalidSchedulerError


class BaseScheduler(ABC):
    """
    Abstract Base Class defining the interface for Learning Rate Schedulers.
    
    API Contract:
    - step(step: Optional[int] = None) -> List[float]
    - get_lr() -> List[float]
    - get_last_lr() -> List[float]
    - state_dict() -> Dict[str, Any]
    - load_state_dict(state_dict: Dict[str, Any]) -> None
    """

    def __init__(
        self,
        optimizer: Union[Optimizer, GPTAdamW],
        config: Optional[SchedulerConfig] = None,
        last_step: int = 0,
    ) -> None:
        """
        Initialize BaseScheduler.
        
        Args:
            optimizer: PyTorch Optimizer or GPTAdamW instance.
            config: Optional SchedulerConfig instance.
            last_step: Initial step integer (default: 0).
        """
        if isinstance(optimizer, GPTAdamW):
            self.pytorch_optimizer: Optimizer = optimizer.optimizer
        elif isinstance(optimizer, Optimizer):
            self.pytorch_optimizer = optimizer
        else:
            raise InvalidSchedulerError(f"Unsupported optimizer type: {type(optimizer)}")

        self.config = config or SchedulerConfig()
        self.last_step = last_step

        # Record initial learning rates for each parameter group
        self.base_lrs: List[float] = [group["lr"] for group in self.pytorch_optimizer.param_groups]
        self.last_lrs: List[float] = list(self.base_lrs)

    @abstractmethod
    def get_lr(self) -> List[float]:
        """
        Compute target learning rate list for the current step.
        
        Returns:
            List of float learning rates corresponding to each parameter group.
        """
        pass

    def get_last_lr(self) -> List[float]:
        """Return the last computed learning rate list."""
        return self.last_lrs

    def step(self, step: Optional[int] = None) -> List[float]:
        """
        Advance step counter and update optimizer parameter group learning rates.
        
        Args:
            step: Optional explicit step integer to jump to.
            
        Returns:
            List of updated float learning rates.
        """
        if step is not None:
            self.last_step = step
        else:
            self.last_step += 1

        values = self.get_lr()

        for param_group, lr in zip(self.pytorch_optimizer.param_groups, values):
            param_group["lr"] = lr

        self.last_lrs = list(values)
        return self.last_lrs

    def state_dict(self) -> Dict[str, Any]:
        """Return scheduler state dictionary for checkpointing."""
        return {
            "last_step": self.last_step,
            "base_lrs": self.base_lrs,
            "last_lrs": self.last_lrs,
            "config_strategy": self.config.strategy,
            "config_max_lr": self.config.max_learning_rate,
            "config_min_lr": self.config.min_learning_rate,
            "config_warmup_steps": self.config.warmup_steps,
            "config_total_steps": self.config.total_training_steps,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """
        Load scheduler state dictionary to resume training.
        
        Args:
            state_dict: Dictionary returned by state_dict().
        """
        self.last_step = state_dict.get("last_step", 0)
        self.base_lrs = state_dict.get("base_lrs", self.base_lrs)
        self.last_lrs = state_dict.get("last_lrs", self.last_lrs)

        # Apply restored learning rates to underlying optimizer
        for param_group, lr in zip(self.pytorch_optimizer.param_groups, self.last_lrs):
            param_group["lr"] = lr
