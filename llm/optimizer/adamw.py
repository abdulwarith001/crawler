"""
GPTAdamW module wrapping PyTorch AdamW with decoupled weight decay parameter grouping and gradient clipping.
"""

import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
from torch.optim import AdamW

from llm.config.training_config import TrainingConfig
from .config import OptimizerConfig
from .exceptions import InvalidOptimizerError
from .gradient_clipping import GradientClipper
from .parameter_groups import ParameterGroupBuilder


class GPTAdamW:
    """
    Production AdamW Optimizer wrapper for custom GPT models.
    
    Features:
    - Segregates 2D Linear/Embedding weights (weight_decay=0.1) from 1D LayerNorm/bias parameters (weight_decay=0.0).
    - Integrated gradient norm clipping (clip_gradients).
    - Memory-efficient zero_grad(set_to_none=True).
    - Full serialization support (state_dict / load_state_dict / save / load).
    """

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.1,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        max_grad_norm: float = 1.0,
        amsgrad: bool = False,
        config: Optional[Union[TrainingConfig, OptimizerConfig]] = None,
    ) -> None:
        """
        Initialize GPTAdamW optimizer.
        
        Args:
            model: PyTorch nn.Module instance.
            learning_rate: Peak learning rate float (default: 3e-4).
            weight_decay: Decoupled weight decay coefficient (default: 0.1).
            betas: Tuple of (beta1, beta2) exponential decay rates (default: (0.9, 0.95)).
            eps: Epsilon float for numerical stability (default: 1e-8).
            max_grad_norm: Maximum gradient norm threshold float (default: 1.0).
            amsgrad: Whether to use AMSGrad variant (default: False).
            config: Optional TrainingConfig or OptimizerConfig instance.
        """
        if not isinstance(model, nn.Module):
            raise InvalidOptimizerError("Input model must be a PyTorch nn.Module")

        if isinstance(config, TrainingConfig):
            self.config = OptimizerConfig.from_training_config(config)
        elif isinstance(config, OptimizerConfig):
            self.config = config
        else:
            self.config = OptimizerConfig(
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                beta1=betas[0],
                beta2=betas[1],
                eps=eps,
                max_grad_norm=max_grad_norm,
                amsgrad=amsgrad,
            )

        self.model = model

        # 1. Build PyTorch parameter groups (2D decayed vs 1D non-decayed)
        self.param_groups = ParameterGroupBuilder.build(
            model=self.model,
            weight_decay=self.config.weight_decay,
        )

        # 2. Instantiate PyTorch native C++ / CUDA fused AdamW optimizer engine
        fused = False
        if torch.cuda.is_available() and hasattr(torch.optim.AdamW, "__init__"):
            try:
                # Check if first param is on CUDA
                first_param = next(self.model.parameters(), None)
                if first_param is not None and first_param.is_cuda:
                    fused = True
            except Exception:
                fused = False

        try:
            self.optimizer = AdamW(
                params=self.param_groups,
                lr=self.config.learning_rate,
                betas=self.config.betas,
                eps=self.config.eps,
                amsgrad=self.config.amsgrad,
                fused=fused,
            )
        except Exception:
            self.optimizer = AdamW(
                params=self.param_groups,
                lr=self.config.learning_rate,
                betas=self.config.betas,
                eps=self.config.eps,
                amsgrad=self.config.amsgrad,
            )

    @property
    def param_groups_data(self) -> List[Dict[str, Any]]:
        """Expose underlying PyTorch optimizer parameter groups."""
        return self.optimizer.param_groups

    def get_learning_rate(self) -> float:
        """Get current learning rate from the first parameter group."""
        return self.optimizer.param_groups[0]["lr"]

    def set_learning_rate(self, lr: float) -> None:
        """
        Update learning rate across all parameter groups (e.g. for LR schedulers).
        
        Args:
            lr: New learning rate float value.
        """
        if lr < 0.0:
            raise InvalidOptimizerError(f"Learning rate must be >= 0.0, got {lr}")
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def clip_gradients(self, max_norm: Optional[float] = None) -> float:
        """
        Clip global gradient norm for all model parameters.
        
        Args:
            max_norm: Optional maximum norm threshold float (defaults to config.max_grad_norm).
            
        Returns:
            Total computed global gradient 2-norm float.
        """
        clip_threshold = max_norm if max_norm is not None else self.config.max_grad_norm
        return GradientClipper.clip(self.model.parameters(), max_norm=clip_threshold)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        """
        Execute single optimization step updating parameters.
        
        Args:
            closure: Optional re-evaluating closure function.
            
        Returns:
            Optional loss float from closure.
        """
        return self.optimizer.step(closure=closure)

    def zero_grad(self, set_to_none: bool = True) -> None:
        """
        Reset parameter gradients to zero or None (memory efficient).
        
        Args:
            set_to_none: If True, sets grad to None instead of zero tensor (default: True).
        """
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> Dict[str, Any]:
        """Return PyTorch optimizer state dictionary."""
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load PyTorch optimizer state dictionary."""
        self.optimizer.load_state_dict(state_dict)

    def save(self, file_path: str) -> None:
        """Save optimizer state_dict to disk file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        torch.save(self.state_dict(), file_path)

    def load(self, file_path: str) -> None:
        """Load optimizer state_dict from disk file."""
        state_dict = torch.load(file_path, weights_only=True)
        self.load_state_dict(state_dict)
