"""
SchedulerFactory module instantiating Learning Rate Scheduler strategy objects.
"""

from typing import Any, Dict, Optional, Union
import torch
from torch.optim import Optimizer

from llm.config.training_config import TrainingConfig
from llm.optimizer.adamw import GPTAdamW
from .base_scheduler import BaseScheduler
from .config import SchedulerConfig
from .constant_scheduler import ConstantScheduler
from .cosine_scheduler import WarmupCosineScheduler
from .exceptions import InvalidSchedulerError
from .polynomial_scheduler import PolynomialScheduler
from .warmup_scheduler import WarmupScheduler
from .wsd_scheduler import WSDScheduler


class SchedulerFactory:
    """
    Factory pattern class for constructing learning rate scheduler strategy objects.
    """

    @staticmethod
    def create(
        optimizer: Union[Optimizer, GPTAdamW],
        config: Optional[Union[SchedulerConfig, TrainingConfig, str]] = None,
        **kwargs: Any,
    ) -> BaseScheduler:
        """
        Create and return a concrete BaseScheduler strategy instance.
        
        Args:
            optimizer: PyTorch Optimizer or GPTAdamW instance.
            config: Optional SchedulerConfig, TrainingConfig, or strategy name string.
            **kwargs: Additional override parameters.
            
        Returns:
            Concrete BaseScheduler strategy instance.
        """
        if isinstance(config, TrainingConfig):
            sched_config = SchedulerConfig.from_training_config(config)
        elif isinstance(config, SchedulerConfig):
            sched_config = config
        elif isinstance(config, str):
            sched_config = SchedulerConfig(strategy=config, **kwargs)
        else:
            kwargs_copy = dict(kwargs)
            strategy_name = kwargs_copy.pop("strategy", "warmup_cosine")
            sched_config = SchedulerConfig(strategy=strategy_name, **kwargs_copy)

        strategy = sched_config.strategy.lower()

        if strategy in ["warmup_cosine", "cosine"]:
            return WarmupCosineScheduler(optimizer=optimizer, config=sched_config)
        elif strategy == "wsd":
            return WSDScheduler(optimizer=optimizer, config=sched_config)
        elif strategy == "warmup":
            return WarmupScheduler(optimizer=optimizer, config=sched_config)
        elif strategy == "constant":
            return ConstantScheduler(optimizer=optimizer, config=sched_config)
        elif strategy == "polynomial":
            return PolynomialScheduler(optimizer=optimizer, config=sched_config)
        else:
            raise InvalidSchedulerError(
                f"Unsupported scheduler strategy '{sched_config.strategy}'. "
                f"Valid strategies: 'warmup_cosine', 'wsd', 'warmup', 'constant', 'polynomial'."
            )
