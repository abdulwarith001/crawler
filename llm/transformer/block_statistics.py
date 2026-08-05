"""
TransformerBlockStatistics module for computing parameter counts and memory diagnostics for GPTTransformerBlock.
"""

from typing import TYPE_CHECKING, Any, Dict, Optional
import torch

if TYPE_CHECKING:
    from .transformer_block import GPTTransformerBlock


class TransformerBlockStatistics:
    """
    Statistical profiler for GPTTransformerBlock parameters, sublayer memory footprint, and architecture details.
    """

    @staticmethod
    def compute(
        block: "GPTTransformerBlock",
        input_tensor: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Compute statistical diagnostics for a GPTTransformerBlock instance.
        
        Args:
            block: GPTTransformerBlock instance.
            input_tensor: Optional input activation tensor.
            
        Returns:
            Dictionary containing statistical metrics.
        """
        embedding_dim = block.config.embedding_dim
        num_heads = block.config.num_heads
        head_dim = block.config.embedding_dim // num_heads
        mlp_hidden_dim = block.config.mlp_hidden_dim

        attn_params = sum(p.numel() for p in block.attn.parameters())
        mlp_params = sum(p.numel() for p in block.mlp.parameters())
        ln1_params = sum(p.numel() for p in block.ln_1.parameters())
        ln2_params = sum(p.numel() for p in block.ln_2.parameters())

        total_params = sum(p.numel() for p in block.parameters())
        trainable_params = sum(p.numel() for p in block.parameters() if p.requires_grad)

        memory_usage_mb = round(sum(p.numel() * p.element_size() for p in block.parameters()) / (1024 * 1024), 2)

        return {
            "embedding_dim": embedding_dim,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "mlp_hidden_dim": mlp_hidden_dim,
            "attention_parameters": attn_params,
            "mlp_parameters": mlp_params,
            "layernorm_parameters": ln1_params + ln2_params,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "memory_usage_mb": memory_usage_mb,
            "block_idx": block.config.block_idx,
            "num_layers": block.config.num_layers,
            "num_layernorms": 2,
            "num_residual_connections": 2,
        }
