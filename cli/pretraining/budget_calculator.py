#!/usr/bin/env python3
"""
CLI utility to calculate max training steps based on financial budget ($) and GPU hourly rate ($/hr).
Supports inspecting existing checkpoints, deducting safety shutdown buffers, and auto-updating train.yaml.

Usage:
    python3 cli/pretraining/budget_calculator.py --budget 150 --hourly-rate 22.0
    python3 cli/pretraining/budget_calculator.py --budget 150 --hourly-rate 22.0 --apply
    python3 cli/pretraining/budget_calculator.py --budget 100 --hourly-rate 14.50 --checkpoint checkpoints/v3_base/checkpoint_v3_step_2226.pt --apply
"""

import argparse
import math
import os
import re
import sys
from typing import Any, Dict, Optional
import yaml


def parse_token_count(val: str) -> int:
    """Parse human-friendly token counts like '10B', '500M', '1.5B', or '10000000000'."""
    s = str(val).strip().upper().replace(",", "").replace("_", "")
    multipliers = {"T": 1_000_000_000_000, "B": 1_000_000_000, "M": 1_000_000, "K": 1_000}
    for suffix, mult in multipliers.items():
        if s.endswith(suffix):
            return int(float(s[:-1]) * mult)
    return int(float(s))


def load_yaml(filepath: str) -> Dict[str, Any]:
    """Load configuration dictionary from YAML file."""
    if not os.path.exists(filepath):
        return {}
    with open(filepath, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def inspect_checkpoint_step(checkpoint_path: str) -> int:
    """Inspect PyTorch checkpoint file to determine current global step."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    try:
        import torch
        # Load lightweight metadata only
        meta = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(meta, dict) and "step" in meta:
            return int(meta["step"])
        if isinstance(meta, dict) and "global_step" in meta:
            return int(meta["global_step"])
        return 0
    except Exception as e:
        print(f"[Warning] Could not inspect checkpoint step ({e}). Assuming step 0.")
        return 0


def update_yaml_max_steps(filepath: str, max_steps: int) -> bool:
    """
    Safely update or insert max_steps in the YAML file preserving existing formatting and comments.
    """
    if not os.path.exists(filepath):
        return False

    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    pattern = r"^(\s*max_steps\s*:\s*).*$"
    if re.search(pattern, content, flags=re.MULTILINE):
        new_content = re.sub(pattern, rf"\g<1>{max_steps}", content, flags=re.MULTILINE)
    else:
        # Append max_steps cleanly at the end of the file
        new_content = content.rstrip() + f"\n\n# Budget-Chunked Auto-Stop\nmax_steps: {max_steps}\n"

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(new_content)
    return True


def calculate_budget(
    budget: float,
    hourly_rate: float,
    config_path: str = "config/yaml/stage1/train.yaml",
    checkpoint_path: Optional[str] = None,
    safety_buffer_minutes: float = 20.0,
    tokens_per_sec: float = 200_000.0,
) -> Dict[str, Any]:
    """
    Calculate maximum steps and token throughput based on budget and hourly rate.
    """
    if budget <= 0:
        raise ValueError(f"Budget must be positive, got ${budget:.2f}")
    if hourly_rate <= 0:
        raise ValueError(f"Hourly rate must be positive, got ${hourly_rate:.2f}/hr")

    cfg = load_yaml(config_path)

    context_length = int(cfg.get("context_length", 4096))
    global_batch_size = int(cfg.get("global_batch_size", 512))
    tokens_per_step = global_batch_size * context_length

    gross_rental_hours = budget / hourly_rate
    gross_rental_seconds = gross_rental_hours * 3600.0

    safety_buffer_seconds = max(0.0, safety_buffer_minutes * 60.0)
    safety_buffer_cost = (safety_buffer_seconds / 3600.0) * hourly_rate

    if gross_rental_seconds <= safety_buffer_seconds:
        raise ValueError(
            f"Budget (${budget:.2f}) only covers {gross_rental_hours:.2f}h, which is less than "
            f"the requested safety buffer of {safety_buffer_minutes:.1f} minutes ({safety_buffer_cost:.2f})."
        )

    net_training_seconds = gross_rental_seconds - safety_buffer_seconds
    net_training_hours = net_training_seconds / 3600.0

    # Step throughput calculation
    seconds_per_step = tokens_per_step / max(1.0, tokens_per_sec)
    sprint_steps = int(net_training_seconds // seconds_per_step)
    tokens_in_sprint = sprint_steps * tokens_per_step

    # Inspect current step if checkpoint is provided
    current_step = 0
    if checkpoint_path:
        current_step = inspect_checkpoint_step(checkpoint_path)
    elif cfg.get("resume_checkpoint"):
        resume_p = cfg.get("resume_checkpoint")
        if os.path.exists(resume_p):
            current_step = inspect_checkpoint_step(resume_p)

    target_max_steps = current_step + sprint_steps

    return {
        "mode": "budget",
        "budget": budget,
        "hourly_rate": hourly_rate,
        "gross_rental_hours": gross_rental_hours,
        "safety_buffer_minutes": safety_buffer_minutes,
        "safety_buffer_cost": safety_buffer_cost,
        "net_training_hours": net_training_hours,
        "net_training_seconds": net_training_seconds,
        "global_batch_size": global_batch_size,
        "context_length": context_length,
        "tokens_per_step": tokens_per_step,
        "tokens_per_sec": tokens_per_sec,
        "seconds_per_step": seconds_per_step,
        "sprint_steps": sprint_steps,
        "tokens_in_sprint": tokens_in_sprint,
        "current_step": current_step,
        "target_max_steps": target_max_steps,
        "config_path": config_path,
    }


def calculate_cost_for_tokens(
    target_tokens: int,
    hourly_rate: float,
    config_path: str = "config/yaml/stage1/train.yaml",
    checkpoint_path: Optional[str] = None,
    safety_buffer_minutes: float = 30.0,
    tokens_per_sec: float = 280_000.0,
) -> Dict[str, Any]:
    """
    Reverse calculator: given desired sprint tokens (e.g. 10B) and GPU hourly rate ($/hr),
    calculate exact steps, runtime, and required dollar funding (including safety buffer).
    """
    if target_tokens <= 0:
        raise ValueError(f"target_tokens must be positive, got {target_tokens}")
    if hourly_rate <= 0:
        raise ValueError(f"Hourly rate must be positive, got ${hourly_rate:.2f}/hr")

    cfg = load_yaml(config_path)
    context_length = int(cfg.get("context_length", 4096))
    global_batch_size = int(cfg.get("global_batch_size", 512))
    tokens_per_step = global_batch_size * context_length

    sprint_steps = math.ceil(target_tokens / max(1, tokens_per_step))
    tokens_in_sprint = sprint_steps * tokens_per_step

    seconds_per_step = tokens_per_step / max(1.0, tokens_per_sec)
    net_training_seconds = sprint_steps * seconds_per_step
    net_training_hours = net_training_seconds / 3600.0

    safety_buffer_seconds = max(0.0, safety_buffer_minutes * 60.0)
    safety_buffer_cost = (safety_buffer_seconds / 3600.0) * hourly_rate

    gross_rental_seconds = net_training_seconds + safety_buffer_seconds
    gross_rental_hours = gross_rental_seconds / 3600.0
    required_budget = gross_rental_hours * hourly_rate

    current_step = 0
    if checkpoint_path:
        current_step = inspect_checkpoint_step(checkpoint_path)
    elif cfg.get("resume_checkpoint"):
        resume_p = cfg.get("resume_checkpoint")
        if os.path.exists(resume_p):
            current_step = inspect_checkpoint_step(resume_p)

    target_max_steps = current_step + sprint_steps

    return {
        "mode": "target_tokens",
        "budget": required_budget,
        "hourly_rate": hourly_rate,
        "gross_rental_hours": gross_rental_hours,
        "safety_buffer_minutes": safety_buffer_minutes,
        "safety_buffer_cost": safety_buffer_cost,
        "net_training_hours": net_training_hours,
        "net_training_seconds": net_training_seconds,
        "global_batch_size": global_batch_size,
        "context_length": context_length,
        "tokens_per_step": tokens_per_step,
        "tokens_per_sec": tokens_per_sec,
        "seconds_per_step": seconds_per_step,
        "sprint_steps": sprint_steps,
        "tokens_in_sprint": tokens_in_sprint,
        "current_step": current_step,
        "target_max_steps": target_max_steps,
        "config_path": config_path,
    }


def main():
    parser = argparse.ArgumentParser(
        description="💰 Budget-Chunked Pre-Training Step Calculator for Nylon 1.35B",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--budget", "-b", type=float, default=None, help="Total dollar budget for this training sprint (e.g. 100)")
    mode_group.add_argument("--target-tokens", "-t", type=str, default=None, help="Desired tokens for this sprint (e.g. 10B, 500M, 10000000000) to calculate required dollar funding")
    parser.add_argument("--hourly-rate", "--rate", "-r", type=float, required=True, help="GPU cluster hourly rental price in USD (e.g. 20.00)")
    parser.add_argument("--config", "-c", type=str, default="config/yaml/stage1/train.yaml", help="Path to Stage 1 training YAML config")
    parser.add_argument("--checkpoint", "-ckpt", type=str, default=None, help="Optional checkpoint path to resume from (reads current step)")
    parser.add_argument("--safety-buffer", type=float, default=20.0, help="Safety shutdown buffer in minutes reserved for final checkpoint & HF upload")
    parser.add_argument("--tokens-per-sec", type=float, default=280_000.0, help="Estimated cluster throughput in tokens/second (default: 280,000 for 8x H100 @ ~88%% efficiency; 318,000 ceiling)")
    parser.add_argument("--apply", action="store_true", default=False, help="Automatically update max_steps in the specified YAML config file")

    args = parser.parse_args()

    try:
        if args.target_tokens is not None:
            parsed_tokens = parse_token_count(args.target_tokens)
            res = calculate_cost_for_tokens(
                target_tokens=parsed_tokens,
                hourly_rate=args.hourly_rate,
                config_path=args.config,
                checkpoint_path=args.checkpoint,
                safety_buffer_minutes=args.safety_buffer,
                tokens_per_sec=args.tokens_per_sec,
            )
        else:
            res = calculate_budget(
                budget=args.budget,
                hourly_rate=args.hourly_rate,
                config_path=args.config,
                checkpoint_path=args.checkpoint,
                safety_buffer_minutes=args.safety_buffer,
                tokens_per_sec=args.tokens_per_sec,
            )
    except Exception as e:
        print(f"\n❌ [Budget Error] {e}\n")
        sys.exit(1)

    # Format human readable output
    gross_h = int(res["gross_rental_hours"])
    gross_m = int((res["gross_rental_hours"] - gross_h) * 60)
    net_h = int(res["net_training_hours"])
    net_m = int((res["net_training_hours"] - net_h) * 60)

    print("\n" + "=" * 70)
    print("💰 NYLON 1.35B BUDGET SPRINT CALCULATOR")
    print("=" * 70)
    budget_label = "Required Funding  " if res.get("mode") == "target_tokens" else "Sprint Budget     "
    print(f"Config File       : {res['config_path']}")
    print(f"{budget_label}: ${res['budget']:.2f}")
    print(f"Hourly Rate       : ${res['hourly_rate']:.2f} / hour")
    print(f"Gross Rental Time : {res['gross_rental_hours']:.2f} hours ({gross_h}h {gross_m}m)")
    print(f"Safety Buffer     : {res['safety_buffer_minutes']:.0f} minutes (${res['safety_buffer_cost']:.2f} reserved for checkpoints & HF sync)")
    print(f"Net Training Time : {res['net_training_hours']:.2f} hours ({net_h}h {net_m}m / {res['net_training_seconds']:,.0f}s)")
    print("-" * 70)
    print(f"Global Batch Size : {res['global_batch_size']:,} sequences ({res['tokens_per_step']:,} tokens / step)")
    print(f"Cluster Speed     : {res['tokens_per_sec']:,.0f} tokens/sec (~{res['seconds_per_step']:.2f}s / step)")
    print("-" * 70)
    print(f"Steps in Sprint   : {res['sprint_steps']:,} optimizer steps")
    print(f"Tokens in Sprint  : ~{res['tokens_in_sprint']/1e9:.2f} Billion tokens ({res['tokens_in_sprint']:,})")
    if res["current_step"] > 0:
        print(f"Resuming Step     : {res['current_step']:,}")
    else:
        print(f"Current Step      : 0 (Fresh Run)")
    print(f"Target max_steps  : {res['target_max_steps']:,}")
    print("=" * 70)

    if args.apply:
        updated = update_yaml_max_steps(args.config, res["target_max_steps"])
        if updated:
            print(f"✅ Successfully updated '{args.config}' with max_steps: {res['target_max_steps']:,}\n")
        else:
            print(f"⚠️ Could not update '{args.config}'. Please set max_steps: {res['target_max_steps']} manually.\n")
    else:
        print(f"💡 Tip: Run with --apply to automatically write max_steps: {res['target_max_steps']} to {args.config}")
        print(f"   Or launch with: bash bin/train_ddp.sh {args.config}\n")


if __name__ == "__main__":
    main()
