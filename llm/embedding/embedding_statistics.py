"""
EmbeddingStatistics module for computing statistical diagnostics on embedding weight matrices.
"""

from typing import TYPE_CHECKING, Any, Dict
import torch

if TYPE_CHECKING:
    from .token_embedding import TokenEmbedding


class EmbeddingStatistics:
    """
    Statistical profiler for TokenEmbedding weight Parameter matrices.
    
    Computes:
    - Vocabulary size & Embedding dimension
    - Parameter counts & memory usage in MB
    - Weight distribution metrics (mean, std, min, max, L2 norm)
    """

    @staticmethod
    def compute(embedding: "TokenEmbedding") -> Dict[str, Any]:
        """
        Compute statistical diagnostics for a TokenEmbedding instance.
        
        Args:
            embedding: TokenEmbedding instance.
            
        Returns:
            Dictionary containing statistical metrics.
        """
        w = embedding.weight.detach().cpu()

        vocab_size = embedding.vocab_size
        embedding_dim = embedding.embedding_dim
        total_params = w.numel()
        trainable_params = sum(p.numel() for p in embedding.parameters() if p.requires_grad)

        # 4 bytes per float32 param
        memory_usage_mb = round((total_params * w.element_size()) / (1024 * 1024), 2)

        weight_mean = float(w.mean().item())
        weight_std = float(w.std().item())
        weight_min = float(w.min().item())
        weight_max = float(w.max().item())
        l2_norm = float(torch.norm(w, p=2).item())

        return {
            "vocab_size": vocab_size,
            "embedding_dim": embedding_dim,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "memory_usage_mb": memory_usage_mb,
            "weight_mean": round(weight_mean, 6),
            "weight_std": round(weight_std, 6),
            "weight_min": round(weight_min, 6),
            "weight_max": round(weight_max, 6),
            "l2_norm": round(l2_norm, 4),
        }
