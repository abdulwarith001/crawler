"""
LayerNormStatistics module for computing statistical diagnostics on Layer Normalization parameters and activations.
"""

from typing import TYPE_CHECKING, Any, Dict, Optional
import torch

if TYPE_CHECKING:
    from .layer_norm import GPTLayerNorm


class LayerNormStatistics:
    """
    Statistical profiler for GPTLayerNorm weight/bias parameters and forward pass activations.
    
    Computes:
    - Embedding dimension & Parameter counts
    - Gamma (scale) and Beta (shift) distributions
    - Input vs. Output activation distributions (mean mu = 0, std sigma = 1)
    """

    @staticmethod
    def compute(
        norm: "GPTLayerNorm",
        input_tensor: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Compute statistical diagnostics for a GPTLayerNorm instance.
        
        Args:
            norm: GPTLayerNorm instance.
            input_tensor: Optional input activation tensor for activation statistics.
            
        Returns:
            Dictionary containing statistical metrics.
        """
        embedding_dim = norm.embedding_dim
        total_params = sum(p.numel() for p in norm.parameters())
        trainable_params = sum(p.numel() for p in norm.parameters() if p.requires_grad)

        memory_usage_mb = round(sum(p.numel() * p.element_size() for p in norm.parameters()) / (1024 * 1024), 6)

        stats: Dict[str, Any] = {
            "embedding_dim": embedding_dim,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "memory_usage_mb": memory_usage_mb,
        }

        if norm.weight is not None:
            w = norm.weight.detach().cpu()
            stats["gamma_mean"] = round(float(w.mean().item()), 6)
            stats["gamma_std"] = round(float(w.std().item()), 6)

        if norm.bias is not None:
            b = norm.bias.detach().cpu()
            stats["beta_mean"] = round(float(b.mean().item()), 6)
            stats["beta_std"] = round(float(b.std().item()), 6)

        if input_tensor is not None:
            inp = input_tensor.detach().cpu()
            out = norm(input_tensor).detach().cpu()

            stats["input_mean"] = round(float(inp.mean().item()), 6)
            stats["input_std"] = round(float(inp.std().item()), 6)
            stats["output_mean"] = round(float(out.mean().item()), 6)
            stats["output_std"] = round(float(out.std().item()), 6)

        return stats
