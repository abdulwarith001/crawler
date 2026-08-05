"""
OptimizerStatistics module computing parameter group counts, gradient norms, and state memory footprints.
"""

from typing import TYPE_CHECKING, Any, Dict, Optional
import torch

if TYPE_CHECKING:
    from .adamw import GPTAdamW


class OptimizerStatistics:
    """
    Statistical profiler for GPTAdamW parameter groups, gradient statistics, and state memory footprint.
    """

    @staticmethod
    def compute(
        optimizer: "GPTAdamW",
        gradient_norm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Compute statistical diagnostics for a GPTAdamW optimizer instance.
        
        Args:
            optimizer: GPTAdamW instance.
            gradient_norm: Optional computed gradient 2-norm float.
            
        Returns:
            Dictionary containing statistical metrics.
        """
        lr = optimizer.get_learning_rate()
        weight_decay = optimizer.config.weight_decay
        betas = optimizer.config.betas
        eps = optimizer.config.eps
        amsgrad = optimizer.config.amsgrad

        decay_group_params = sum(p.numel() for p in optimizer.param_groups_data[0]["params"])
        no_decay_group_params = sum(p.numel() for p in optimizer.param_groups_data[1]["params"])
        total_trainable_params = decay_group_params + no_decay_group_params

        # Compute gradient statistics if gradients are present
        grads = [p.grad for p in optimizer.model.parameters() if p.requires_grad and p.grad is not None]

        if grads:
            avg_grad = float(torch.stack([g.abs().mean() for g in grads]).mean().item())
            max_grad = float(torch.stack([g.abs().max() for g in grads]).max().item())
            if gradient_norm is None:
                total_sq = sum(g.norm(2).item() ** 2 for g in grads)
                grad_norm = float(total_sq ** 0.5)
            else:
                grad_norm = gradient_norm
        else:
            avg_grad = 0.0
            max_grad = 0.0
            grad_norm = gradient_norm if gradient_norm is not None else 0.0

        # Optimizer state memory estimation (exp_avg + exp_avg_sq for each parameter tensor = 2 x P x 4 bytes FP32)
        optimizer_state_bytes = total_trainable_params * 2 * 4
        optimizer_state_mb = round(optimizer_state_bytes / (1024 * 1024), 2)

        return {
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "betas": betas,
            "eps": eps,
            "amsgrad": amsgrad,
            "decay_group_params": decay_group_params,
            "no_decay_group_params": no_decay_group_params,
            "total_trainable_params": total_trainable_params,
            "gradient_norm": round(grad_norm, 6),
            "average_gradient": round(avg_grad, 6),
            "maximum_gradient": round(max_grad, 6),
            "optimizer_state_mb": optimizer_state_mb,
        }
