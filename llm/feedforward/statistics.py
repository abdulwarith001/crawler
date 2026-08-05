"""
FeedForwardStatistics module for computing statistical diagnostics on FFN projection weights and activations.
"""

from typing import TYPE_CHECKING, Any, Dict, Optional
import torch

if TYPE_CHECKING:
    from .feed_forward import GPTFeedForward


class FeedForwardStatistics:
    """
    Statistical profiler for GPTFeedForward parameters, activation shapes, and memory footprint.
    
    Computes:
    - Input embedding dimension & expanded MLP hidden dimension
    - Parameter counts & memory usage in MB
    - fc1 and fc2 weight/bias distribution metrics (mean, std)
    """

    @staticmethod
    def compute(
        ffn: "GPTFeedForward",
        input_tensor: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Compute statistical diagnostics for a GPTFeedForward instance.
        
        Args:
            ffn: GPTFeedForward instance.
            input_tensor: Optional input activation tensor for activation statistics.
            
        Returns:
            Dictionary containing statistical metrics.
        """
        embedding_dim = ffn.embedding_dim
        mlp_hidden_dim = ffn.mlp_hidden_dim
        expansion_ratio = round(mlp_hidden_dim / embedding_dim, 2)

        total_params = sum(p.numel() for p in ffn.parameters())
        trainable_params = sum(p.numel() for p in ffn.parameters() if p.requires_grad)

        memory_usage_mb = round(sum(p.numel() * p.element_size() for p in ffn.parameters()) / (1024 * 1024), 2)

        fc1_w = ffn.fc1.weight.detach().cpu()
        fc2_w = ffn.fc2.weight.detach().cpu()

        stats: Dict[str, Any] = {
            "embedding_dim": embedding_dim,
            "mlp_hidden_dim": mlp_hidden_dim,
            "expansion_ratio": expansion_ratio,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "memory_usage_mb": memory_usage_mb,
            "activation_name": ffn.config.activation,
            "fc1_weight_mean": round(float(fc1_w.mean().item()), 6),
            "fc1_weight_std": round(float(fc1_w.std().item()), 6),
            "fc2_weight_mean": round(float(fc2_w.mean().item()), 6),
            "fc2_weight_std": round(float(fc2_w.std().item()), 6),
        }

        if ffn.fc1.bias is not None:
            fc1_b = ffn.fc1.bias.detach().cpu()
            stats["fc1_bias_mean"] = round(float(fc1_b.mean().item()), 6)

        if ffn.fc2.bias is not None:
            fc2_b = ffn.fc2.bias.detach().cpu()
            stats["fc2_bias_mean"] = round(float(fc2_b.bias.mean().item() if hasattr(fc2_b, 'bias') else fc2_b.mean().item()), 6)

        return stats
