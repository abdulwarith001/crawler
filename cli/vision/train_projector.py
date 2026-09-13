#!/usr/bin/env python3
"""
CLI Stage 1 Alignment Training Runner for Nylon Vision.

Trains ONLY the Multimodal Projector (~10.5M parameters) to align visual patch features
with the Nylon language model's latent embedding space.
The Vision Encoder and Nylon Transformer are 100% frozen.
"""

import argparse
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional

import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llm.config.defaults import get_preset
from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer
from llm.vision.collator import MultimodalDataCollator, splice_multimodal_labels
from llm.vision.dataset import MultimodalDataset
from llm.vision.encoder import VisionEncoderWrapper
from llm.vision.projector import VisionProjector
from llm.vision.splicer import splice_multimodal_embeddings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Nylon Vision: Stage 1 Alignment Training (Projector Warmup)"
    )
    parser.add_argument(
        "--config",
        "-cfg",
        type=str,
        default="config/yaml/vision/train_projector.yaml",
        help="Path to training YAML configuration file",
    )
    parser.add_argument(
        "--train-file",
        "--train_file",
        type=str,
        default=None,
        dest="train_file",
        help="Path to training JSONL file (overrides config data.train_file)",
    )
    parser.add_argument(
        "--val-file",
        "--val_file",
        type=str,
        default=None,
        dest="val_file",
        help="Path to validation JSONL file (overrides config data.val_file)",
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
        "--llm-checkpoint",
        "--llm_checkpoint",
        type=str,
        default=None,
        dest="llm_checkpoint",
        help="Path to pretrained Nylon LLM checkpoint (.pt)",
    )
    parser.add_argument(
        "--tokenizer",
        "-t",
        type=str,
        default="models/tokenizer",
        help="Path to trained Tokenizer directory",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "-o",
        type=str,
        default=None,
        dest="output_dir",
        help="Directory to save trained projector checkpoint",
    )
    parser.add_argument(
        "--preset",
        "-p",
        type=str,
        default=None,
        help="Fallback Nylon architecture preset if checkpoint has no metadata ('small', etc.)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Peak learning rate for AdamW optimizer (default: 1e-3)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs (default: 1)",
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        type=int,
        default=8,
        dest="batch_size",
        help="Per-device batch size",
    )
    parser.add_argument(
        "--max-steps",
        "--max_steps",
        type=int,
        default=None,
        dest="max_steps",
        help="Optional maximum training steps limit (useful for dry runs)",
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


def train_projector_step(
    model: GPTModel,
    encoder: VisionEncoderWrapper,
    projector: VisionProjector,
    batch: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float = 1.0,
) -> float:
    """
    Executes a single forward, backward, and optimization step.
    Gradients update ONLY the projector parameters.
    """
    projector.train()
    optimizer.zero_grad()

    input_ids = batch["input_ids"].to(device)
    raw_labels = batch["labels"].to(device)
    images = batch["images"].to(device) if batch["images"] is not None else None
    insert_indices = batch["image_insert_indices"]

    # 1. Vision Encoder forward pass (no gradients needed)
    with torch.no_grad():
        if images is not None and images.numel() > 0:
            patch_features = encoder(images)  # (B, 576, 768)
        else:
            patch_features = None

    # 2. Vision Projector forward pass (requires gradients)
    if patch_features is not None:
        visual_tokens = projector(patch_features)  # (B, 144, 2048)
    else:
        visual_tokens = None

    # 3. Lookup text token embeddings from LLM embedding stack
    text_embeddings = model.embedding_stack.tok_emb(input_ids)

    # 4. Splice visual tokens into continuous embedding sequence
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

    # 5. Forward pass through Nylon LLM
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

    # 7. Backward pass into projector
    loss.backward()
    torch.nn.utils.clip_grad_norm_(projector.parameters(), max_grad_norm)
    optimizer.step()

    return loss.item()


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
    print(f"🚀 Nylon Vision: Stage 1 Alignment Training")
    print(f"=======================================================")
    print(f"Device: {device}")

    cfg_data: Dict[str, Any] = {}
    if args.config and os.path.exists(args.config):
        print(f"Loading YAML configuration from: {args.config}")
        with open(args.config, "r", encoding="utf-8") as f:
            cfg_data = yaml.safe_load(f) or {}

    data_cfg = cfg_data.get("data", {})
    model_cfg = cfg_data.get("model", {})
    train_cfg = cfg_data.get("training", {})
    ckpt_cfg = cfg_data.get("checkpoints", {})

    # Resolve dataset paths
    train_file = args.train_file or data_cfg.get("train_file")
    val_file = args.val_file or data_cfg.get("val_file")
    if not train_file and args.data_dir:
        train_file = os.path.join(args.data_dir, "train.jsonl")
    if not val_file and args.data_dir:
        val_file = os.path.join(args.data_dir, "val.jsonl")

    output_dir = args.output_dir or ckpt_cfg.get("output_dir", "checkpoints/vision")
    llm_checkpoint = args.llm_checkpoint or model_cfg.get("llm_checkpoint")
    peak_lr = args.lr if args.lr != 1e-3 else train_cfg.get("learning_rate", 1e-3)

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
        fallback_preset = args.preset or model_cfg.get("fallback_preset") or model_cfg.get("llm_preset") or "small"
        print(f"Using architecture preset: '{fallback_preset}' (no model_config found in checkpoint)")
        model_config = get_preset(fallback_preset)

    model = GPTModel(model_config)
    if state_dict is not None:
        model.load_state_dict(state_dict, strict=False)

    model.to(device)
    # Freeze 100% of LLM weights
    for param in model.parameters():
        param.requires_grad = False
    model.eval()

    # 2. Load Vision Encoder
    vision_cfg = cfg_data.get("vision", {})
    encoder_backbone = vision_cfg.get("encoder", "google/siglip-base-patch16-384")
    use_pretrained = vision_cfg.get("pretrained", True) and not getattr(args, "no_pretrained_vision", False)

    encoder = VisionEncoderWrapper(
        image_size=vision_cfg.get("image_size", 384),
        patch_size=vision_cfg.get("patch_size", 16),
        vision_dim=768,
        model_name=encoder_backbone,
        pretrained=use_pretrained,
    )
    encoder.to(device)
    encoder.freeze()

    # 3. Initialize Vision Projector (The sole trainable module)
    projector = VisionProjector(
        grid_size=24,
        vision_dim=768,
        llm_dim=model_config.embedding_dim,
        use_spatial_merge=True,
    )
    projector.to(device)

    trainable_params = sum(p.numel() for p in projector.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in encoder.parameters())

    print(f"Trainable Parameters (Projector): {trainable_params:,} (~{trainable_params / 1e6:.2f}M)")
    print(f"Frozen Parameters (ViT + LLM):    {frozen_params:,} (~{frozen_params / 1e6:.2f}M)")
    print(f"Trainable Ratio:                  {trainable_params / (trainable_params + frozen_params) * 100:.2f}%\n")

    # Ingest training dynamics from YAML
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    adam_beta1 = float(train_cfg.get("adam_beta1", 0.9))
    adam_beta2 = float(train_cfg.get("adam_beta2", 0.95))
    adam_eps = float(train_cfg.get("adam_eps", 1.0e-8))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    epochs = args.epochs if args.epochs != 1 else int(train_cfg.get("epochs", 1))
    batch_size = args.batch_size if args.batch_size != 8 else int(train_cfg.get("batch_size", 16))
    gradient_accumulation_steps = int(train_cfg.get("gradient_accumulation_steps", 4))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.03))
    lr_scheduler_type = str(train_cfg.get("lr_scheduler_type", "cosine"))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.01))
    max_seq_len = int(data_cfg.get("max_seq_len", 2048))
    save_interval_steps = int(ckpt_cfg.get("save_interval_steps", 500))

    optimizer = torch.optim.AdamW(
        projector.parameters(),
        lr=peak_lr,
        weight_decay=weight_decay,
        betas=(adam_beta1, adam_beta2),
        eps=adam_eps,
    )

    # Save initial / final checkpoint directory
    os.makedirs(output_dir, exist_ok=True)
    out_checkpoint = os.path.join(output_dir, "projector_stage1.pt")

    print(f"Projector initialized successfully. Ready to train.")
    torch.save({
        "stage": 1,
        "projector_state_dict": projector.state_dict(),
        "trainable_params": trainable_params,
        "llm_dim": model_config.embedding_dim,
        "vision_dim": 768,
        "max_visual_tokens": int(vision_cfg.get("num_visual_tokens", 144)),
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
            "stage": "stage1_projector_alignment",
            "learning_rate": peak_lr,
            "weight_decay": weight_decay,
            "adam_beta1": adam_beta1,
            "adam_beta2": adam_beta2,
            "adam_eps": adam_eps,
            "max_grad_norm": max_grad_norm,
            "epochs": epochs,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "warmup_ratio": warmup_ratio,
            "lr_scheduler_type": lr_scheduler_type,
            "min_lr_ratio": min_lr_ratio,
            "save_interval_steps": save_interval_steps,
        },
        "data_config": {
            "train_file": train_file,
            "val_file": val_file,
            "max_seq_len": max_seq_len,
        },
    }, out_checkpoint)
    print(f"Saved initial projector checkpoint to: {out_checkpoint}")


if __name__ == "__main__":
    main()
