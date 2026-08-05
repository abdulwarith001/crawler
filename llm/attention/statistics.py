"""
AttentionStatistics module for computing statistical diagnostics on Multi-Head Attention parameters and activation tensors.
"""

from typing import TYPE_CHECKING, Any, Dict, Optional
import torch

if TYPE_CHECKING:
    from .multi_head_attention import CausalSelfAttention


class AttentionStatistics:
    """
    Statistical profiler for CausalSelfAttention parameters, attention matrix shapes, and memory footprint.
    """

    @staticmethod
    def compute(
        attn: "CausalSelfAttention",
        input_tensor: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Compute statistical diagnostics for a CausalSelfAttention instance.
        
        Args:
            attn: CausalSelfAttention instance.
            input_tensor: Optional input activation tensor.
            
        Returns:
            Dictionary containing statistical metrics.
        """
        embedding_dim = attn.embedding_dim
        num_heads = attn.num_heads
        head_dim = attn.head_dim

        qkv_params = sum(p.numel() for p in attn.qkv_proj.parameters())
        c_proj_params = sum(p.numel() for p in attn.c_proj.parameters())
        total_params = sum(p.numel() for p in attn.parameters())
        trainable_params = sum(p.numel() for p in attn.parameters() if p.requires_grad)

        memory_usage_mb = round(sum(p.numel() * p.element_size() for p in attn.parameters()) / (1024 * 1024), 2)

        c_proj_w = attn.c_proj.weight.detach().cpu()

        stats: Dict[str, Any] = {
            "embedding_dim": embedding_dim,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "qkv_parameters": qkv_params,
            "c_proj_parameters": c_proj_params,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "memory_usage_mb": memory_usage_mb,
            "c_proj_weight_mean": round(float(c_proj_w.mean().item()), 6),
            "c_proj_weight_std": round(float(c_proj_w.std().item()), 6),
        }

        if attn.qkv_proj.fused:
            w = attn.qkv_proj.c_attn.weight.detach().cpu()
            stats["qkv_weight_mean"] = round(float(w.mean().item()), 6)
            stats["qkv_weight_std"] = round(float(w.std().item()), 6)

        return stats
