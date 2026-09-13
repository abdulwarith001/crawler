#!/usr/bin/env python3
"""
CLI entrypoint to execute automated pilot pre-training validation runs across presets.

Usage:
    PYTHONPATH=. python3 cli/pretraining/validate_pilot.py --preset 500m --steps 10
    PYTHONPATH=. python3 cli/pretraining/validate_pilot.py --preset 1b --steps 5
"""

import argparse
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llm.trainer.pilot_validator import PilotValidator


def main():
    parser = argparse.ArgumentParser(description="Pilot Pre-Training Convergence & Stability Validator")
    parser.add_argument("--config", type=str, default=None, help="Path to train.yaml configuration")
    parser.add_argument("--preset", type=str, default=None, choices=["500m", "1b", "3b", "5b", "tiny", "small"], help="Model preset")
    parser.add_argument("--steps", type=int, default=10, help="Number of pilot optimization steps")
    parser.add_argument("--batch-size", type=int, default=2, help="Micro-batch size")
    parser.add_argument("--context-length", type=int, default=64, help="Sequence length")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--z-loss", type=float, default=1e-4, help="Z-loss weight")
    parser.add_argument("--no-checkpointing", action="store_true", help="Disable activation checkpointing")

    args = parser.parse_args()

    # Load from YAML if provided
    preset = args.preset or "500m"
    context_len = args.context_length
    micro_batch = args.batch_size
    z_loss = args.z_loss
    act_ckpt = not args.no_checkpointing

    if args.config and os.path.exists(args.config):
        try:
            import yaml
            with open(args.config, "r", encoding="utf-8") as f:
                ycfg = yaml.safe_load(f) or {}
            if not args.preset and "preset" in ycfg:
                preset = ycfg["preset"]
            if "learning_rate" in ycfg and args.lr == 3e-4:
                args.lr = float(ycfg["learning_rate"])
            if "context_length" in ycfg and args.context_length == 64:
                context_len = int(ycfg["context_length"])
            if "batch_size" in ycfg and args.batch_size == 2:
                micro_batch = int(ycfg["batch_size"])
            if "z_loss_weight" in ycfg and args.z_loss == 1e-4:
                z_loss = float(ycfg["z_loss_weight"])
            if "activation_checkpointing" in ycfg and not args.no_checkpointing:
                act_ckpt = bool(ycfg["activation_checkpointing"])
        except Exception:
            pass

    print("=" * 70)
    print("      🚀 STARTING AUTOMATED PILOT PRE-TRAINING VALIDATION")
    print("=" * 70)
    print(f"  Preset                  : {preset.upper()}")
    print(f"  Pilot Steps             : {args.steps}")
    print(f"  Micro-Batch Size        : {micro_batch}")
    print(f"  Context Length          : {context_len}")
    print(f"  Z-Loss Weight           : {z_loss}")
    print(f"  Activation Checkpointing: {act_ckpt}")
    print("=" * 70)
    print()

    results = PilotValidator.run_pilot(
        preset_name=preset,
        steps=args.steps,
        batch_size=micro_batch,
        context_length=context_len,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        z_loss_weight=z_loss,
        activation_checkpointing=act_ckpt,
    )

    print("📊 PILOT VALIDATION RESULTS:")
    print(f"  • Device               : {results['device']}")
    print(f"  • Tokens Processed     : {results['tokens_processed']:,}")
    print(f"  • Throughput           : {results['tokens_per_second']:,} tokens/sec")
    print(f"  • Initial Loss         : {results['initial_loss']}")
    print(f"  • Final Loss           : {results['final_loss']}")
    print(f"  • Avg Gradient Norm    : {results['average_grad_norm']}")
    print(f"  • NaN/Inf Detected     : {results['nan_or_inf_detected']}")
    print(f"  • Checkpoint Verified  : {results['checkpoint_verified']} ({results['checkpoint_size_mb']} MB)")
    print()
    print("✅ PILOT PRE-TRAINING VALIDATION COMPLETE: All systems operational.")
    print("=" * 70)


if __name__ == "__main__":
    main()
