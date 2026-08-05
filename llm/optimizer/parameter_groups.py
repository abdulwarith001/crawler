"""
ParameterGroupBuilder module segregating 2D weight matrices for weight decay from 1D bias/LayerNorm parameters.
"""

from typing import Any, Dict, List
import torch
import torch.nn as nn
from .exceptions import InvalidOptimizerError, ParameterGroupError


class ParameterGroupBuilder:
    """
    Utility module for segregating PyTorch model parameters into AdamW weight decay groups.
    
    GPT Parameter Group Segregation Rules:
    1. Decayed Group (weight_decay = weight_decay):
       - All 2D weight matrices (Linear projection weights W, Token & Position Embedding tables).
       
    2. Non-Decayed Group (weight_decay = 0.0):
       - All 1D parameters (LayerNorm gain gamma, LayerNorm bias beta, Linear projection biases b).
       
    Why exclude 1D parameters?
    In LayerNorm and Linear bias layers, 1D parameters act as scaling and shift offsets.
    Applying weight decay to bias vectors causes activation distribution collapse during deep training!
    """

    @staticmethod
    def build(model: nn.Module, weight_decay: float = 0.1) -> List[Dict[str, Any]]:
        """
        Build PyTorch parameter groups for AdamW optimizer.
        
        Args:
            model: PyTorch nn.Module model instance.
            weight_decay: Decoupled weight decay coefficient float (default: 0.1).
            
        Returns:
            List of parameter group dictionaries for torch.optim.AdamW.
        """
        if not isinstance(model, nn.Module):
            raise InvalidOptimizerError("Input model must be a PyTorch nn.Module")

        decay_params: List[nn.Parameter] = []
        no_decay_params: List[nn.Parameter] = []

        seen_param_ids = set()

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            # Deduplicate tied parameters by tensor memory pointer ID
            param_id = id(param)
            if param_id in seen_param_ids:
                continue
            seen_param_ids.add(param_id)

            # Rule: 1D parameters (biases, LayerNorm scale/bias) -> No Weight Decay
            # 2D+ parameters (Linear weights, Embedding tables) -> Decoupled Weight Decay
            if param.dim() < 2 or name.endswith("bias") or "ln_" in name or "layer_norm" in name or "norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        if not decay_params and not no_decay_params:
            raise ParameterGroupError("Model contains no trainable parameters for optimization!")

        return [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
