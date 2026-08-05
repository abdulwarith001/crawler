"""
GPTStatistics module for computing parameter counts and memory diagnostics for GPTModel.
"""

from typing import TYPE_CHECKING, Any, Dict, Optional
import torch
from .weight_tying import WeightTying

if TYPE_CHECKING:
    from .model import GPTModel


class GPTStatistics:
    """
    Statistical profiler for GPTModel parameters, memory footprint, and sublayer parameter breakdowns.
    """

    @staticmethod
    def compute(
        model: "GPTModel",
        input_tensor: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Compute statistical diagnostics for a GPTModel instance.
        
        Args:
            model: GPTModel instance.
            input_tensor: Optional input token ID tensor.
            
        Returns:
            Dictionary containing statistical metrics.
        """
        vocab_size = model.config.vocab_size
        context_length = model.config.context_length
        embedding_dim = model.config.embedding_dim
        num_layers = model.config.num_layers
        num_heads = model.config.num_heads
        mlp_hidden_dim = model.config.mlp_hidden_dim
        weight_tying = model.config.weight_tying

        emb_params = sum(p.numel() for p in model.embedding_stack.parameters())
        blocks_params = sum(p.numel() for p in model.blocks.parameters())
        ln_f_params = sum(p.numel() for p in model.ln_f.parameters())
        lm_head_params = sum(p.numel() for p in model.lm_head.parameters())

        is_tied = WeightTying.is_tied(model.embedding_stack, model.lm_head) if weight_tying else False

        # PyTorch model.parameters() automatically deduplicates identical tied parameter references
        unique_parameters = set(model.parameters())
        total_params = sum(p.numel() for p in unique_parameters)
        trainable_params = sum(p.numel() for p in unique_parameters if p.requires_grad)

        memory_usage_mb = round(total_params * 4 / (1024 * 1024), 2)  # FP32 memory

        return {
            "vocab_size": vocab_size,
            "context_length": context_length,
            "embedding_dim": embedding_dim,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "mlp_hidden_dim": mlp_hidden_dim,
            "weight_tying": weight_tying,
            "weights_tied_verified": is_tied,
            "embedding_parameters": emb_params,
            "transformer_parameters": blocks_params,
            "ln_f_parameters": ln_f_params,
            "lm_head_parameters": lm_head_params,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "memory_usage_mb": memory_usage_mb,
        }
