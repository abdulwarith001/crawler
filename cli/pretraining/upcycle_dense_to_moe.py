"""
Upcycling Tool: Convert Dense Nylon Checkpoints into Sparse MoE Checkpoints.

Takes a pretrained Dense GPT checkpoint and upcycles it into an MoE model:
- Replicates dense FFN weights to all N experts in designated MoE layers.
- Adds optional symmetry-breaking noise to facilitate expert differentiation during training.
- Initializes router gating weights with small standard deviation.
- Preserves all attention, layer norm, token embedding, and LM head weights identically.
"""

import argparse
import os
import copy
import torch

from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel


def upcycle_dense_to_moe(
    input_checkpoint_path: str,
    output_checkpoint_path: str,
    num_experts: int = 8,
    top_k_experts: int = 2,
    every_n_layers: int = 2,
    noise_std: float = 1e-4,
) -> None:
    """Upcycle a dense checkpoint to a sparse MoE checkpoint."""
    if not os.path.exists(input_checkpoint_path):
        raise FileNotFoundError(f"Input checkpoint not found at: {input_checkpoint_path}")

    print(f"Loading dense checkpoint from: {input_checkpoint_path}")
    checkpoint = torch.load(input_checkpoint_path, map_location="cpu")

    # Extract state_dict and config
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        dense_state_dict = checkpoint["state_dict"]
        metadata = checkpoint.get("metadata", {})
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        dense_state_dict = checkpoint["model_state_dict"]
        metadata = checkpoint.get("metadata", {})
    else:
        dense_state_dict = checkpoint
        metadata = {}

    moe_state_dict = {}

    # Inspect total layers by checking block indices
    layer_indices = set()
    for key in dense_state_dict.keys():
        if key.startswith("blocks."):
            idx = int(key.split(".")[1])
            layer_indices.add(idx)

    num_layers = max(layer_indices) + 1 if layer_indices else 0
    print(f"Detected {num_layers} transformer layers in dense checkpoint.")

    moe_layers = [i for i in range(num_layers) if (i % every_n_layers == 0)]
    print(f"Configuring MoE for layers: {moe_layers}")

    for key, tensor in dense_state_dict.items():
        # Check if this parameter belongs to an MLP in an MoE layer
        parts = key.split(".")
        if len(parts) >= 3 and parts[0] == "blocks" and parts[2] == "mlp":
            layer_idx = int(parts[1])
            mlp_subpath = ".".join(parts[3:])

            if layer_idx in moe_layers:
                # Replicate to all N experts
                for expert_idx in range(num_experts):
                    expert_key = f"blocks.{layer_idx}.mlp.experts.{expert_idx}.{mlp_subpath}"
                    expert_tensor = tensor.clone()
                    if noise_std > 0.0 and expert_tensor.is_floating_point():
                        noise = torch.randn_like(expert_tensor) * noise_std
                        expert_tensor.add_(noise)
                    moe_state_dict[expert_key] = expert_tensor
                continue

        # Otherwise copy directly (attention, norm, embeddings, lm_head, dense layers)
        moe_state_dict[key] = tensor.clone()

    # Determine d_model reliably from token embedding or transformer weights
    if "embedding_stack.token_embedding.weight" in dense_state_dict:
        d_model = dense_state_dict["embedding_stack.token_embedding.weight"].shape[1]
    else:
        # Fallback: scan any blocks.{i}.ln_1 weight
        d_model = None
        for k, v in dense_state_dict.items():
            if "ln_1" in k and "weight" in k:
                d_model = v.shape[0]
                break
        if d_model is None:
            raise ValueError("Could not deduce d_model from dense state dict!")

    # Initialize router weights for MoE layers
    has_linear_bias = any(
        (k.startswith("blocks.") and "mlp" in k and k.endswith(".bias"))
        for k in dense_state_dict.keys()
    )

    for layer_idx in moe_layers:
        router_weight_key = f"blocks.{layer_idx}.mlp.router.gate.weight"
        # Linear layer weight shape is (out_features, in_features) -> (num_experts, d_model)
        router_weight = torch.randn(num_experts, d_model) * 0.02
        moe_state_dict[router_weight_key] = router_weight

        if has_linear_bias:
            router_bias_key = f"blocks.{layer_idx}.mlp.router.gate.bias"
            moe_state_dict[router_bias_key] = torch.zeros(num_experts)

    print(f"Generated MoE state dict with {len(moe_state_dict)} tensors (was {len(dense_state_dict)}).")

    os.makedirs(os.path.dirname(os.path.abspath(output_checkpoint_path)), exist_ok=True)
    out_checkpoint = {
        "state_dict": moe_state_dict,
        "metadata": {
            **metadata,
            "use_moe": True,
            "num_experts": num_experts,
            "top_k_experts": top_k_experts,
            "moe_every_n_layers": every_n_layers,
            "moe_layers": moe_layers,
            "upcycled_from": input_checkpoint_path,
        },
    }
    torch.save(out_checkpoint, output_checkpoint_path)
    print(f"Successfully saved upcycled MoE checkpoint to: {output_checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description="Upcycle Dense checkpoint to MoE checkpoint.")
    parser.add_argument("--input-checkpoint", "-i", type=str, required=True, help="Path to input dense checkpoint (.pt)")
    parser.add_argument("--output-checkpoint", "-o", type=str, required=True, help="Path to output MoE checkpoint (.pt)")
    parser.add_argument("--num-experts", type=int, default=8, help="Number of experts per MoE layer (default: 8)")
    parser.add_argument("--top-k-experts", type=int, default=2, help="Top-k active experts (default: 2)")
    parser.add_argument("--every-n-layers", type=int, default=2, help="MoE layer placement interval (default: 2)")
    parser.add_argument("--noise-std", type=float, default=1e-4, help="Symmetry breaking noise std (default: 1e-4)")

    args = parser.parse_args()
    upcycle_dense_to_moe(
        input_checkpoint_path=args.input_checkpoint,
        output_checkpoint_path=args.output_checkpoint,
        num_experts=args.num_experts,
        top_k_experts=args.top_k_experts,
        every_n_layers=args.every_n_layers,
        noise_std=args.noise_std,
    )


if __name__ == "__main__":
    main()
