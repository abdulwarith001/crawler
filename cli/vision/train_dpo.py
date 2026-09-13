#!/usr/bin/env python3
"""
CLI Stage 3 Multimodal Direct Preference Optimization (MM-DPO) Runner for Nylon Vision.

Optimizes the multimodal policy (Projector + LoRA Attention Adapters) directly against
a frozen reference model to eliminate object hallucination and enforce visual factual grounding.
"""

import argparse
import copy
import os
from typing import Any, Dict, List, Optional, Tuple
import yaml

import torch
import torch.nn as nn

from llm.config.defaults import get_preset
from llm.config.model_config import ModelConfig
from llm.dpo.loss.dpo_loss import DPOLoss
from llm.gpt.model import GPTModel
from llm.vision.collator import splice_multimodal_labels
from llm.vision.encoder import VisionEncoderWrapper
from llm.vision.lora import apply_lora_to_model, get_lora_parameters
from llm.vision.projector import VisionProjector
from llm.vision.splicer import splice_multimodal_embeddings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Nylon Vision: Stage 3 Multimodal DPO Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/yaml/vision/train_dpo.yaml",
        help="Path to training YAML configuration file",
    )
    parser.add_argument(
        "--train-file",
        "--train_file",
        type=str,
        default=None,
        dest="train_file",
        help="Path to preference training JSONL file (overrides config data.train_file)",
    )
    parser.add_argument(
        "--val-file",
        "--val_file",
        type=str,
        default=None,
        dest="val_file",
        help="Path to preference validation JSONL file (overrides config data.val_file)",
    )
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        type=str,
        default=None,
        dest="data_dir",
        help="Optional data directory containing train.jsonl and val.jsonl",
    )
    parser.add_argument(
        "--preset",
        "-p",
        type=str,
        default=None,
        help="Fallback architecture preset if checkpoint has no metadata ('small', etc.)",
    )
    parser.add_argument(
        "--llm-checkpoint",
        "--llm_checkpoint",
        type=str,
        default=None,
        dest="llm_checkpoint",
        help="Path to pretrained Nylon LLM base checkpoint (.pt)",
    )
    parser.add_argument(
        "--reference-checkpoint",
        "--reference_checkpoint",
        type=str,
        default=None,
        dest="reference_checkpoint",
        help="Path to Stage 2 instruction-tuned reference checkpoint (.pt)",
    )
    parser.add_argument(
        "--tokenizer",
        "-t",
        type=str,
        default=None,
        help="Path to trained Tokenizer directory",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "-o",
        type=str,
        default=None,
        dest="output_dir",
        help="Directory to save DPO-tuned checkpoints",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
        help="DPO temperature beta (default: 0.1)",
    )
    parser.add_argument(
        "--length-normalization",
        "--length_normalization",
        action="store_true",
        default=True,
        dest="length_normalization",
        help="Normalize log probabilities by token sequence length",
    )
    parser.add_argument(
        "--lr-projector",
        "--lr_projector",
        type=float,
        default=1e-5,
        dest="lr_projector",
        help="Learning rate for projector parameters (default: 1e-5)",
    )
    parser.add_argument(
        "--lr-lora",
        "--lr_lora",
        type=float,
        default=5e-5,
        dest="lr_lora",
        help="Learning rate for LoRA adapter parameters (default: 5e-5)",
    )
    parser.add_argument(
        "--lora-rank",
        "--lora_rank",
        type=int,
        default=16,
        dest="lora_rank",
        help="LoRA rank dimension r (default: 16)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of DPO training epochs (default: 1)",
    )
    parser.add_argument(
        "--no-pretrained-vision",
        action="store_true",
        dest="no_pretrained_vision",
        help="Disable downloading pretrained vision weights (used for testing)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Execution device target",
    )
    return parser


def compute_multimodal_logps(
    model: GPTModel,
    visual_tokens: Optional[torch.Tensor],
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    insert_indices: List[Any],
    dpo_loss_fn: DPOLoss,
    length_normalization: bool = True,
) -> torch.Tensor:
    """
    Computes sequence-level log probabilities for a multimodal sequence with spliced image embeddings.
    """
    # 1. Lookup text embeddings
    text_embeddings = model.embedding_stack.tok_emb(input_ids)

    # 2. Splice visual tokens and target labels
    if visual_tokens is not None and insert_indices and any(insert_indices):
        spliced_embeds, _ = splice_multimodal_embeddings(
            text_embeddings=text_embeddings,
            visual_tokens=visual_tokens,
            image_insert_indices=insert_indices,
        )
        aligned_labels = splice_multimodal_labels(
            text_labels=labels,
            image_insert_indices=insert_indices,
            num_visual_tokens=visual_tokens.shape[1],
            ignore_index=-100,
        )
    else:
        spliced_embeds = text_embeddings
        aligned_labels = labels

    # 3. Model forward pass
    logits = model(inputs_embeds=spliced_embeds)

    # 4. Extract sequence log-probs on target tokens
    logps = dpo_loss_fn.get_batch_logps(
        logits=logits,
        labels=aligned_labels,
        length_normalization=length_normalization,
    )
    return logps


def train_dpo_step(
    policy_model: GPTModel,
    reference_model: GPTModel,
    policy_projector: VisionProjector,
    reference_projector: VisionProjector,
    encoder: VisionEncoderWrapper,
    batch: Dict[str, Any],
    dpo_loss_fn: DPOLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float = 1.0,
    length_normalization: bool = True,
) -> Tuple[float, Dict[str, float]]:
    """
    Executes a single Multimodal DPO forward/backward training step on a chosen/rejected preference pair.
    """
    optimizer.zero_grad()

    chosen_ids = batch["chosen_input_ids"].to(device)
    chosen_labels = batch["chosen_labels"].to(device)
    rejected_ids = batch["rejected_input_ids"].to(device)
    rejected_labels = batch["rejected_labels"].to(device)
    images = batch.get("images")
    if images is not None and isinstance(images, torch.Tensor):
        images = images.to(device)
    insert_indices = batch.get("image_insert_indices", [])

    # 1. Shared Vision Encoder (frozen, no gradients)
    with torch.no_grad():
        if images is not None and images.numel() > 0:
            patch_features = encoder(images)
        else:
            patch_features = None

    # 2. Policy forward pass (requires grad)
    if patch_features is not None:
        policy_visual = policy_projector(patch_features)
    else:
        policy_visual = None

    policy_chosen_logps = compute_multimodal_logps(
        model=policy_model,
        visual_tokens=policy_visual,
        input_ids=chosen_ids,
        labels=chosen_labels,
        insert_indices=insert_indices,
        dpo_loss_fn=dpo_loss_fn,
        length_normalization=length_normalization,
    )

    policy_rejected_logps = compute_multimodal_logps(
        model=policy_model,
        visual_tokens=policy_visual,
        input_ids=rejected_ids,
        labels=rejected_labels,
        insert_indices=insert_indices,
        dpo_loss_fn=dpo_loss_fn,
        length_normalization=length_normalization,
    )

    # 3. Reference forward pass (100% frozen, no gradients)
    with torch.no_grad():
        if patch_features is not None:
            ref_visual = reference_projector(patch_features)
        else:
            ref_visual = None

        ref_chosen_logps = compute_multimodal_logps(
            model=reference_model,
            visual_tokens=ref_visual,
            input_ids=chosen_ids,
            labels=chosen_labels,
            insert_indices=insert_indices,
            dpo_loss_fn=dpo_loss_fn,
            length_normalization=length_normalization,
        )

        ref_rejected_logps = compute_multimodal_logps(
            model=reference_model,
            visual_tokens=ref_visual,
            input_ids=rejected_ids,
            labels=rejected_labels,
            insert_indices=insert_indices,
            dpo_loss_fn=dpo_loss_fn,
            length_normalization=length_normalization,
        )

    # 4. Compute DPO Loss and implicit reward metrics
    loss, metrics_tensor = dpo_loss_fn(
        policy_chosen_logps=policy_chosen_logps,
        policy_rejected_logps=policy_rejected_logps,
        reference_chosen_logps=ref_chosen_logps,
        reference_rejected_logps=ref_rejected_logps,
    )

    # 5. Backward pass into policy parameters
    loss.backward()

    # Clip gradients
    policy_params = [p for p in policy_model.parameters() if p.requires_grad] + [
        p for p in policy_projector.parameters() if p.requires_grad
    ]
    if policy_params:
        torch.nn.utils.clip_grad_norm_(policy_params, max_grad_norm)

    optimizer.step()

    metrics_scalar = {k: v.item() for k, v in metrics_tensor.items()}
    return loss.item(), metrics_scalar


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Device detection
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"\n=======================================================")
    print(f"🚀 Nylon Vision: Stage 3 Multimodal DPO Training")
    print(f"=======================================================")
    print(f"Device: {device}")
    print(f"Temperature Beta: {args.beta}")

    # 0. Load Configuration & Resolve Paths
    cfg_data: Dict[str, Any] = {}
    if args.config and os.path.exists(args.config):
        print(f"Loading YAML configuration from: {args.config}")
        with open(args.config, "r", encoding="utf-8") as f:
            cfg_data = yaml.safe_load(f) or {}

    data_cfg = cfg_data.get("data", {})
    model_cfg = cfg_data.get("model", {})
    ckpt_cfg = cfg_data.get("checkpoints", {})

    train_file = args.train_file or data_cfg.get("train_file")
    val_file = args.val_file or data_cfg.get("val_file")
    if not train_file and args.data_dir:
        train_file = os.path.join(args.data_dir, "train.jsonl")
    if not val_file and args.data_dir:
        val_file = os.path.join(args.data_dir, "val.jsonl")

    llm_checkpoint = args.llm_checkpoint or model_cfg.get("llm_checkpoint")
    ref_checkpoint = args.reference_checkpoint or ckpt_cfg.get("reference_checkpoint", "checkpoints/vision/instruct/instruct_tier_b.pt")
    output_dir = args.output_dir or ckpt_cfg.get("output_dir", "checkpoints/vision/dpo")
    tokenizer_dir = args.tokenizer or model_cfg.get("tokenizer_dir", "models/v3/tokenizer")

    if train_file:
        print(f"Train Dataset: {train_file} (exists: {os.path.exists(train_file)})")
    if val_file:
        print(f"Validation Dataset: {val_file} (exists: {os.path.exists(val_file)})")
    if tokenizer_dir:
        print(f"Tokenizer Directory: {tokenizer_dir} (exists: {os.path.exists(tokenizer_dir)})")

    # 1. Infer Architecture from Reference Checkpoint or LLM Checkpoint
    model_config: Optional[ModelConfig] = None
    candidate_checkpoints = [p for p in [ref_checkpoint, llm_checkpoint] if p and os.path.exists(p)]

    for candidate_path in candidate_checkpoints:
        try:
            ckpt = torch.load(candidate_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and "model_config" in ckpt and ckpt["model_config"] is not None:
                cfg_raw = ckpt["model_config"]
                if isinstance(cfg_raw, ModelConfig):
                    model_config = cfg_raw
                    print(f"Inferred model architecture from '{candidate_path}': ({model_config.num_layers}L, {model_config.embedding_dim}D, {model_config.num_heads}H)")
                    break
                elif isinstance(cfg_raw, dict):
                    model_config = ModelConfig.from_dict(cfg_raw) if hasattr(ModelConfig, "from_dict") else ModelConfig(**cfg_raw)
                    print(f"Inferred model architecture from '{candidate_path}': ({model_config.num_layers}L, {model_config.embedding_dim}D, {model_config.num_heads}H)")
                    break
        except Exception:
            pass

    if model_config is None:
        fallback_preset = args.preset or model_cfg.get("fallback_preset") or "small"
        print(f"Using architecture preset: '{fallback_preset}' (no model_config found in checkpoints)")
        model_config = get_preset(fallback_preset)

    # 1. Initialize Base Models
    ref_model = GPTModel(model_config).to(device)
    policy_model = GPTModel(model_config).to(device)

    # 2. Load Base LLM Weights (from llm_checkpoint or embedded in ref_checkpoint)
    base_loaded = False
    for ckpt_path in [llm_checkpoint, ref_checkpoint]:
        if ckpt_path and os.path.exists(ckpt_path):
            try:
                base_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                state = base_data.get("model_state_dict", base_data.get("model"))
                if state and isinstance(state, dict):
                    clean_state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items() if "lora_" not in k}
                    ref_model.load_state_dict(clean_state, strict=False)
                    policy_model.load_state_dict(clean_state, strict=False)
                    base_loaded = True
                    print(f"Loaded base LLM weights from '{ckpt_path}'.")
                    break
            except Exception as e:
                print(f"Note: Could not load base weights from '{ckpt_path}': {e}")

    # 3. Apply LoRA to Reference and Policy Models
    apply_lora_to_model(ref_model, rank=args.lora_rank, alpha=32.0)
    apply_lora_to_model(policy_model, rank=args.lora_rank, alpha=32.0)

    # 4. Initialize Projectors
    ref_projector = VisionProjector(
        grid_size=24,
        vision_dim=768,
        llm_dim=model_config.embedding_dim,
        use_spatial_merge=True,
    ).to(device)

    policy_projector = VisionProjector(
        grid_size=24,
        vision_dim=768,
        llm_dim=model_config.embedding_dim,
        use_spatial_merge=True,
    ).to(device)

    # 5. Load Trained Stage 2 Weights (Projector & LoRA) from Reference Checkpoint
    if ref_checkpoint and os.path.exists(ref_checkpoint):
        try:
            print(f"Loading Stage 2 reference checkpoint from '{ref_checkpoint}'...")
            ref_data = torch.load(ref_checkpoint, map_location="cpu", weights_only=False)

            # Projector weights
            proj_dict = ref_data.get("projector_state_dict") or ref_data.get("policy_projector_state_dict")
            if proj_dict and isinstance(proj_dict, dict):
                ref_projector.load_state_dict(proj_dict, strict=False)
                policy_projector.load_state_dict(proj_dict, strict=False)
                print("Loaded warm projector weights into reference and policy projectors.")

            # LoRA weights
            lora_dict = ref_data.get("lora_state_dict") or ref_data.get("policy_lora_state_dict")
            if lora_dict and isinstance(lora_dict, dict):
                ref_model.load_state_dict(lora_dict, strict=False)
                policy_model.load_state_dict(lora_dict, strict=False)
                print("Loaded Stage 2 LoRA adapter weights into reference and policy models.")
        except Exception as e:
            print(f"Warning: Failed to load Stage 2 weights from '{ref_checkpoint}': {e}")

    # 6. Freeze Reference Model & Projector (100% frozen target for Bradley-Terry)
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model.eval()

    for p in ref_projector.parameters():
        p.requires_grad = False
    ref_projector.eval()

    # 7. Policy Model & Projector in Train Mode
    policy_model.train()
    policy_projector.train()

    # 8. Initialize Shared Vision Encoder (100% frozen)
    vision_cfg = cfg_data.get("vision", {})
    encoder_backbone = vision_cfg.get("encoder", "google/siglip-base-patch16-384")
    use_pretrained = vision_cfg.get("pretrained", True) and not getattr(args, "no_pretrained_vision", False)

    encoder = VisionEncoderWrapper(
        image_size=vision_cfg.get("image_size", 384),
        patch_size=vision_cfg.get("patch_size", 16),
        vision_dim=768,
        model_name=encoder_backbone,
        pretrained=use_pretrained,
    ).to(device)
    encoder.freeze()

    # 4. Parameter Auditing
    proj_trainable = sum(p.numel() for p in policy_projector.parameters() if p.requires_grad)
    lora_trainable = sum(p.numel() for p in policy_model.parameters() if p.requires_grad)
    total_trainable = proj_trainable + lora_trainable

    print(f"\nPolicy Model Parameter Audit:")
    print(f"  Projector Trainable: {proj_trainable:,} (~{proj_trainable / 1e6:.2f}M)")
    print(f"  LoRA Trainable:      {lora_trainable:,} (~{lora_trainable / 1e6:.2f}M)")
    print(f"  Total Trainable:     {total_trainable:,} (~{total_trainable / 1e6:.2f}M)")

    # Ingest training and DPO parameters from YAML
    train_cfg = cfg_data.get("training", {})
    dpo_cfg = cfg_data.get("dpo", {})
    lr_cfg = cfg_data.get("learning_rates", {})

    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    epochs = args.epochs if args.epochs != 1 else int(train_cfg.get("epochs", 1))
    batch_size = int(train_cfg.get("batch_size", 2))
    gradient_accumulation_steps = int(train_cfg.get("gradient_accumulation_steps", 4))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.05))
    max_seq_len = int(data_cfg.get("max_seq_len", 4096))
    save_every_steps = int(ckpt_cfg.get("save_every_steps", 500))

    beta = args.beta if args.beta != 0.1 else float(dpo_cfg.get("beta", 0.1))
    label_smoothing = float(dpo_cfg.get("label_smoothing", 0.0))
    length_normalization = bool(dpo_cfg.get("length_normalization", True))
    lr_projector = args.lr_projector if args.lr_projector != 1e-5 else float(lr_cfg.get("projector", 1e-5))
    lr_lora = args.lr_lora if args.lr_lora != 5e-5 else float(lr_cfg.get("lora", 5e-5))

    # 5. Optimizer
    optimizer = torch.optim.AdamW([
        {"params": [p for p in policy_projector.parameters() if p.requires_grad], "lr": lr_projector},
        {"params": get_lora_parameters(policy_model), "lr": lr_lora},
    ], weight_decay=weight_decay)

    dpo_loss_fn = DPOLoss(
        beta=beta,
        label_smoothing=label_smoothing,
        length_normalization=length_normalization,
    )

    # 6. Checkpoint Output Setup
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "dpo_initial.pt")

    torch.save({
        "stage": 3,
        "model_config": model_config,
        "vision_config": {
            "encoder": encoder_backbone,
            "image_size": int(vision_cfg.get("image_size", 384)),
            "patch_size": int(vision_cfg.get("patch_size", 16)),
            "num_visual_tokens": int(vision_cfg.get("num_visual_tokens", 144)),
            "grid_size": 24,
            "spatial_merge_size": 2,
        },
        "training_config": {
            "stage": 3,
            "epochs": epochs,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "max_grad_norm": max_grad_norm,
            "warmup_ratio": warmup_ratio,
            "weight_decay": weight_decay,
            "beta": beta,
            "label_smoothing": label_smoothing,
            "length_normalization": length_normalization,
            "lr_projector": lr_projector,
            "lr_lora": lr_lora,
            "lora_rank": args.lora_rank,
            "save_every_steps": save_every_steps,
        },
        "data_config": {
            "train_file": train_file,
            "val_file": val_file,
            "max_seq_len": max_seq_len,
        },
        "model_state_dict": {k: v for k, v in policy_model.state_dict().items() if "lora_" not in k},
        "projector_state_dict": policy_projector.state_dict(),
        "policy_projector_state_dict": policy_projector.state_dict(),
        "lora_state_dict": {k: v for k, v in policy_model.state_dict().items() if "lora_" in k},
        "policy_lora_state_dict": {k: v for k, v in policy_model.state_dict().items() if "lora_" in k},
        "lora_rank": args.lora_rank,
        "trainable_params": total_trainable,
    }, out_path)
    print(f"Saved initial DPO checkpoint to: {out_path}\n")


if __name__ == "__main__":
    main()
