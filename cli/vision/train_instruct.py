#!/usr/bin/env python3
"""
CLI Stage 2 Instruction Tuning Runner for Nylon Vision.

Executes multimodal instruction tuning across three controlled experimental tiers:
- Tier A: Projector-Only (ViT & LLM 100% frozen).
- Tier B: LoRA Attention Adaptation (ViT & LLM base frozen, LoRA on Q/K/V attention projections).
- Tier C: Full Multimodal SFT (ViT frozen, full LLM & projector trained).
"""

import argparse
import os
from typing import Any, Dict, List, Optional, Tuple
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.config.defaults import get_preset
from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.vision.collator import splice_multimodal_labels
from llm.vision.encoder import VisionEncoderWrapper
from llm.vision.lora import apply_lora_to_model, get_lora_parameters, merge_lora_weights
from llm.vision.projector import VisionProjector
from llm.vision.splicer import splice_multimodal_embeddings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Nylon Vision: Stage 2 Instruction Tuning Runner (Tier A/B/C)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/yaml/vision/train_instruct.yaml",
        help="Path to training YAML configuration file",
    )
    parser.add_argument(
        "--train-file",
        "--train_file",
        type=str,
        default=None,
        dest="train_file",
        help="Path to instruction training JSONL file (overrides config data.train_file)",
    )
    parser.add_argument(
        "--val-file",
        "--val_file",
        type=str,
        default=None,
        dest="val_file",
        help="Path to instruction validation JSONL file (overrides config data.val_file)",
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
        "--tier",
        type=str,
        default=None,
        choices=["A", "B", "C", "tier_a", "tier_b", "tier_c"],
        help="Experimental tier: 'A' (Projector-only), 'B' (LoRA attention), 'C' (Full SFT). Overrides YAML config if provided.",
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
        help="Path to pretrained Nylon LLM checkpoint (.pt)",
    )
    parser.add_argument(
        "--projector-checkpoint",
        "--projector_checkpoint",
        type=str,
        default=None,
        dest="projector_checkpoint",
        help="Path to Stage 1 warm projector checkpoint (.pt)",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "-o",
        type=str,
        default=None,
        dest="output_dir",
        help="Directory to save instruction-tuned checkpoints",
    )
    parser.add_argument(
        "--lora-rank",
        "--lora_rank",
        type=int,
        default=16,
        dest="lora_rank",
        help="LoRA rank dimension r for Tier B (default: 16)",
    )
    parser.add_argument(
        "--lora-alpha",
        "--lora_alpha",
        type=float,
        default=32.0,
        dest="lora_alpha",
        help="LoRA scaling factor alpha for Tier B (default: 32.0)",
    )
    parser.add_argument(
        "--lr-projector",
        "--lr_projector",
        type=float,
        default=2e-5,
        dest="lr_projector",
        help="Learning rate for projector parameters (default: 2e-5)",
    )
    parser.add_argument(
        "--lr-lora",
        "--lr_lora",
        type=float,
        default=2e-4,
        dest="lr_lora",
        help="Learning rate for LoRA adapter parameters in Tier B (default: 2e-4)",
    )
    parser.add_argument(
        "--lr-llm",
        "--lr_llm",
        type=float,
        default=1e-5,
        dest="lr_llm",
        help="Learning rate for full LLM in Tier C (default: 1e-5)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Number of training epochs (default: 2)",
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        type=int,
        default=4,
        dest="batch_size",
        help="Per-device batch size",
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


def train_instruct_step(
    model: GPTModel,
    encoder: VisionEncoderWrapper,
    projector: VisionProjector,
    batch: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float = 1.0,
) -> float:
    """
    Executes a single multimodal instruction-tuning forward/backward training step.

    Loss is evaluated strictly on assistant response tokens. All visual positions
    and prompt tokens receive label -100 (ignored by CrossEntropyLoss).
    """
    optimizer.zero_grad()

    input_ids = batch["input_ids"].to(device)
    raw_labels = batch["labels"].to(device)
    images = batch.get("images")
    if images is not None and isinstance(images, torch.Tensor):
        images = images.to(device)
    insert_indices = batch.get("image_insert_indices", [])

    # 1. Vision Encoder forward pass (always frozen, no grad)
    with torch.no_grad():
        if images is not None and images.numel() > 0:
            patch_features = encoder(images)  # (B, 576, 768)
        else:
            patch_features = None

    # 2. Vision Projector forward pass
    if patch_features is not None:
        visual_tokens = projector(patch_features)  # (B, 144, llm_dim)
    else:
        visual_tokens = None

    # 3. Lookup text token embeddings from LLM embedding stack
    text_embeddings = model.embedding_stack.tok_emb(input_ids)

    # 4. Splice visual tokens and target labels
    if visual_tokens is not None and insert_indices and any(insert_indices):
        spliced_embeds, _ = splice_multimodal_embeddings(
            text_embeddings=text_embeddings,
            visual_tokens=visual_tokens,
            image_insert_indices=insert_indices,
        )
        aligned_labels = splice_multimodal_labels(
            text_labels=raw_labels,
            image_insert_indices=insert_indices,
            num_visual_tokens=visual_tokens.shape[1],
            ignore_index=-100,
        )
    else:
        spliced_embeds = text_embeddings
        aligned_labels = raw_labels

    # 5. Forward pass through LLM
    logits = model(inputs_embeds=spliced_embeds)

    # 6. Causal Next-Token Cross-Entropy Loss
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = aligned_labels[:, 1:].contiguous()

    vocab_size = shift_logits.shape[-1]
    loss = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,
    )

    # 7. Backward pass & optimizer step
    loss.backward()

    # Clip gradients across all active parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad] + [
        p for p in projector.parameters() if p.requires_grad
    ]
    if trainable_params:
        torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)

    optimizer.step()
    return loss.item()


def validate_and_resolve_tier(
    cfg_data: Dict[str, Any],
    cli_tier: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Validates tier enablement configuration and resolves the active tier.

    Enforces strict mutual exclusivity:
    - Exactly ONE tier must be marked `enabled: true` in the YAML config.
    - If multiple tiers have `enabled: true`, raises ValueError (hard-fail).
    - If zero tiers have `enabled: true` and no CLI tier is provided, raises ValueError (hard-fail).
    - If CLI tier is provided, validates that it refers to a valid tier.
    """
    tiers_cfg = cfg_data.get("tiers", {})
    enabled_tiers = [
        k for k, v in tiers_cfg.items()
        if isinstance(v, dict) and v.get("enabled", False) is True
    ]

    if len(enabled_tiers) > 1:
        raise ValueError(
            f"Configuration validation failed: Multiple tiers enabled simultaneously: {enabled_tiers}. "
            f"Exactly ONE tier must have 'enabled: true', and all other tiers must have 'enabled: false'. "
            f"Training hard-failed."
        )

    if cli_tier is not None:
        selected_tier = cli_tier.lower()
        if not selected_tier.startswith("tier_"):
            selected_tier = f"tier_{selected_tier}"
        if tiers_cfg and selected_tier not in tiers_cfg:
            raise ValueError(
                f"Invalid tier '{cli_tier}'. Must be one of {list(tiers_cfg.keys())}"
            )
    else:
        if len(enabled_tiers) == 0:
            raise ValueError(
                f"Configuration validation failed: No tier is enabled in configuration. "
                f"Exactly ONE tier ('tier_a', 'tier_b', or 'tier_c') must have 'enabled: true'. "
                f"Training hard-failed."
            )
        selected_tier = enabled_tiers[0]

    tier_cfg = tiers_cfg.get(selected_tier, {})
    return selected_tier, tier_cfg


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # 0. Load Configuration & Resolve Paths
    cfg_data: Dict[str, Any] = {}
    if args.config and os.path.exists(args.config):
        print(f"Loading YAML configuration from: {args.config}")
        with open(args.config, "r", encoding="utf-8") as f:
            cfg_data = yaml.safe_load(f) or {}

    # Validate and resolve the single enabled tier
    active_tier_name, tier_cfg = validate_and_resolve_tier(cfg_data, args.tier)
    tier_normalized = active_tier_name.upper().replace("TIER_", "")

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
    print(f"🚀 Nylon Vision: Stage 2 Instruction Tuning (Tier {tier_normalized} - {tier_cfg.get('name', active_tier_name)})")
    print(f"=======================================================")
    print(f"Device: {device}")
    print(f"Active Tier: {active_tier_name}")

    data_cfg = cfg_data.get("data", {})
    model_cfg = cfg_data.get("model", {})
    ckpt_cfg = cfg_data.get("checkpoints", {})

    # Resolve tier-specific hyperparameters
    lr_projector = tier_cfg.get("lr_projector", args.lr_projector)
    lr_lora = tier_cfg.get("lr_lora", args.lr_lora)
    lr_llm = tier_cfg.get("lr_llm", args.lr_llm)
    lora_cfg = tier_cfg.get("lora", {})
    lora_rank = lora_cfg.get("rank", args.lora_rank)
    lora_alpha = lora_cfg.get("alpha", args.lora_alpha)
    lora_dropout = lora_cfg.get("dropout", 0.05)
    target_modules = lora_cfg.get("target_modules", ["c_attn", "q_proj", "v_proj"])

    train_file = args.train_file or data_cfg.get("train_file")
    val_file = args.val_file or data_cfg.get("val_file")
    if not train_file and args.data_dir:
        train_file = os.path.join(args.data_dir, "train.jsonl")
    if not val_file and args.data_dir:
        val_file = os.path.join(args.data_dir, "val.jsonl")

    llm_checkpoint = args.llm_checkpoint or model_cfg.get("llm_checkpoint")
    projector_checkpoint = args.projector_checkpoint or ckpt_cfg.get("stage1_projector_checkpoint", "checkpoints/vision/projector_stage1.pt")
    output_dir = args.output_dir or ckpt_cfg.get("output_dir", "checkpoints/vision/instruct")

    if train_file:
        print(f"Train Dataset: {train_file} (exists: {os.path.exists(train_file)})")
    if val_file:
        print(f"Validation Dataset: {val_file} (exists: {os.path.exists(val_file)})")

    # 1. Load Nylon Language Model & Infer Architecture
    model_config: Optional[ModelConfig] = None
    state_dict = None

    if llm_checkpoint and os.path.exists(llm_checkpoint):
        print(f"Loading LLM weights from: {llm_checkpoint}")
        ckpt = torch.load(llm_checkpoint, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            if "model_config" in ckpt and ckpt["model_config"] is not None:
                cfg_raw = ckpt["model_config"]
                if isinstance(cfg_raw, ModelConfig):
                    model_config = cfg_raw
                elif isinstance(cfg_raw, dict):
                    model_config = ModelConfig.from_dict(cfg_raw) if hasattr(ModelConfig, "from_dict") else ModelConfig(**cfg_raw)
            state_dict = ckpt.get("model_state_dict", ckpt)
        else:
            state_dict = ckpt

    if model_config is not None:
        print(f"Inferred model architecture from checkpoint: ({model_config.num_layers}L, {model_config.embedding_dim}D, {model_config.num_heads}H)")
    else:
        fallback_preset = args.preset or model_cfg.get("fallback_preset") or "small"
        print(f"Using architecture preset: '{fallback_preset}' (no model_config found in checkpoint)")
        model_config = get_preset(fallback_preset)

    model = GPTModel(model_config)
    if state_dict is not None:
        model.load_state_dict(state_dict, strict=False)

    model.to(device)

    # 2. Configure Tier Parameters
    if tier_normalized == "A":
        # Tier A: Projector Only (ViT & LLM 100% frozen)
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
        print("Tier A: LLM base weights 100% frozen. Adapting Projector only.")

    elif tier_normalized == "B":
        # Tier B: LoRA Attention Adaptation (ViT & LLM base frozen, LoRA trained)
        apply_lora_to_model(
            model,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            target_names=target_modules,
        )
        print(f"Tier B: Injected LoRA adapters (rank={lora_rank}, alpha={lora_alpha}) into {target_modules}.")

    elif tier_normalized == "C":
        # Tier C: Full SFT
        for param in model.parameters():
            param.requires_grad = True
        model.train()
        print("Tier C: Full Multimodal SFT. All LLM parameters trainable.")

    # 3. Vision Encoder (Always 100% frozen)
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

    # 4. Vision Projector
    projector = VisionProjector(
        grid_size=24,
        vision_dim=768,
        llm_dim=model_config.embedding_dim,
        use_spatial_merge=True,
    ).to(device)

    if projector_checkpoint and os.path.exists(projector_checkpoint):
        print(f"Loading Stage 1 warm projector from: {projector_checkpoint}")
        ckpt = torch.load(projector_checkpoint, map_location="cpu", weights_only=False)
        state_dict_proj = ckpt.get("projector_state_dict", ckpt)
        projector.load_state_dict(state_dict_proj, strict=False)

    projector.train()

    # 5. Parameter Auditing
    proj_trainable = sum(p.numel() for p in projector.parameters() if p.requires_grad)
    llm_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    vit_trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)

    total_trainable = proj_trainable + llm_trainable + vit_trainable
    total_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad) + sum(
        p.numel() for p in encoder.parameters() if not p.requires_grad
    )

    print(f"\nParameter Audit:")
    print(f"  Projector Trainable: {proj_trainable:,} (~{proj_trainable / 1e6:.2f}M)")
    print(f"  LLM Trainable:       {llm_trainable:,} (~{llm_trainable / 1e6:.2f}M)")
    print(f"  ViT Trainable:       {vit_trainable:,} (must be 0)")
    print(f"  Total Trainable:     {total_trainable:,} (~{total_trainable / 1e6:.2f}M)")
    print(f"  Total Frozen:        {total_frozen:,} (~{total_frozen / 1e6:.2f}M)")
    print(f"  Trainable Ratio:     {total_trainable / (total_trainable + total_frozen) * 100:.2f}%\n")

    # Ingest training dynamics from YAML
    train_cfg = cfg_data.get("training", {})
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    epochs = args.epochs if args.epochs != 2 else int(train_cfg.get("epochs", 2))
    batch_size = args.batch_size if args.batch_size != 4 else int(train_cfg.get("batch_size", 4))
    gradient_accumulation_steps = int(train_cfg.get("gradient_accumulation_steps", 4))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.03))
    max_seq_len = int(data_cfg.get("max_seq_len", 4096))
    save_every_steps = int(ckpt_cfg.get("save_every_steps", 1000))

    # 6. Optimizer Construction with Differential Learning Rates
    param_groups = [
        {"params": [p for p in projector.parameters() if p.requires_grad], "lr": lr_projector}
    ]
    if tier_normalized == "B":
        lora_params = get_lora_parameters(model)
        param_groups.append({"params": lora_params, "lr": lr_lora})
    elif tier_normalized == "C":
        llm_params = [p for p in model.parameters() if p.requires_grad]
        param_groups.append({"params": llm_params, "lr": lr_llm})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    # 7. Checkpoint Output Setup
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"instruct_tier_{tier_normalized.lower()}.pt")

    torch.save({
        "stage": 2,
        "tier": tier_normalized,
        "tier_name": active_tier_name,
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
            "stage": 2,
            "tier": active_tier_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "max_grad_norm": max_grad_norm,
            "warmup_ratio": warmup_ratio,
            "weight_decay": weight_decay,
            "lr_projector": lr_projector,
            "lr_lora": lr_lora if tier_normalized == "B" else None,
            "lr_llm": lr_llm if tier_normalized == "C" else None,
            "lora_rank": lora_rank if tier_normalized == "B" else None,
            "lora_alpha": lora_alpha if tier_normalized == "B" else None,
            "lora_dropout": lora_dropout if tier_normalized == "B" else None,
            "target_modules": target_modules if tier_normalized == "B" else None,
            "save_every_steps": save_every_steps,
        },
        "data_config": {
            "train_file": train_file,
            "val_file": val_file,
            "max_seq_len": max_seq_len,
        },
        "projector_state_dict": projector.state_dict(),
        "model_state_dict": model.state_dict() if tier_normalized == "C" else {k: v for k, v in model.state_dict().items() if "lora_" not in k},
        "lora_state_dict": {k: v for k, v in model.state_dict().items() if "lora_" in k} if tier_normalized == "B" else None,
        "lora_rank": lora_rank if tier_normalized == "B" else None,
        "trainable_params": total_trainable,
    }, out_path)
    print(f"Initialized Stage 2 checkpoint saved to: {out_path}\n")


if __name__ == "__main__":
    main()
