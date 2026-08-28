"""
Gradient diagnostics and numerical stability monitor for RL training.
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn


class GradientDiagnostics:
    """
    Monitors gradients, parameter update norms, zero-grad fractions, and NaN/Inf anomalies.
    """

    @staticmethod
    def check_gradients(model: nn.Module) -> Dict[str, float]:
        """
        Inspects model parameters and gradients.
        """
        total_norm_sq = 0.0
        param_norm_sq = 0.0
        total_params = 0
        zero_grad_params = 0
        nan_count = 0
        inf_count = 0

        for p in model.parameters():
            if not p.requires_grad:
                continue

            param_norm_sq += p.data.norm(2).item() ** 2
            total_params += p.numel()

            if p.grad is None:
                zero_grad_params += p.numel()
                continue

            grad = p.grad.data
            if torch.isnan(grad).any():
                nan_count += 1
            if torch.isinf(grad).any():
                inf_count += 1

            g_norm = grad.norm(2).item()
            if g_norm == 0.0:
                zero_grad_params += p.numel()
            total_norm_sq += g_norm ** 2

        grad_norm = total_norm_sq ** 0.5
        param_norm = param_norm_sq ** 0.5
        zero_grad_fraction = (zero_grad_params / total_params) if total_params > 0 else 0.0

        return {
            "grad_norm": grad_norm,
            "param_norm": param_norm,
            "zero_grad_fraction": zero_grad_fraction,
            "nan_gradients": nan_count,
            "inf_gradients": inf_count,
        }

    @staticmethod
    def compute_param_update_norm(
        old_params: Dict[str, torch.Tensor],
        current_model: nn.Module,
    ) -> Dict[str, float]:
        """
        Calculates the parameter update delta norm: || theta_new - theta_old ||
        """
        diff_norm_sq = 0.0
        param_norm_sq = 0.0

        for name, param in current_model.named_parameters():
            if name in old_params and param.requires_grad:
                old_p = old_params[name].to(param.device)
                diff = (param.data - old_p).norm(2).item()
                diff_norm_sq += diff ** 2
                param_norm_sq += param.data.norm(2).item() ** 2

        update_norm = diff_norm_sq ** 0.5
        param_norm = param_norm_sq ** 0.5
        update_ratio = (update_norm / (param_norm + 1e-8))

        return {
            "param_update_norm": update_norm,
            "update_ratio": update_ratio,
        }
