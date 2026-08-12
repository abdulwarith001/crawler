#!/usr/bin/env python3
"""
CLI entrypoint for Post-Training Benchmark Evaluation.

Evaluates a trained PyTorch GPT checkpoint against the test dataset split
(data/test.bin, output/datasets/txt/test.txt, or output/datasets/jsonl/test.jsonl).

Usage examples:
    # 1. Evaluate best checkpoint on test split:
    python evaluate.py --checkpoint checkpoints/best_checkpoint.pt --tokenizer models/tokenizer

    # 2. Evaluate specific checkpoint with custom batch size and report path:
    python evaluate.py \
        --checkpoint checkpoints/best_checkpoint_small.pt \
        --tokenizer models/tokenizer \
        --split test \
        --batch-size 16 \
        --output-report output/benchmark_results.json
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from llm.config.defaults import get_preset
from llm.dataloader.config import TrainingConfig
from llm.dataloader.datamodule import GPTDataModule
from llm.gpt.model import GPTModel
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.tokenizer.tokenizer import Tokenizer
from llm.trainer.evaluator import Evaluator


def print_evaluation_report(report: Dict[str, Any]) -> None:
    """Print formatted terminal report."""
    print("\n==================================================")
    print("         GPT FINAL BENCHMARK EVALUATION           ")
    print("==================================================")
    print(f"Checkpoint File     : {report['checkpoint_path']}")
    print(f"Dataset Split       : {report['split'].upper()}")
    print(f"Model Preset        : {report['preset']}")
    print(f"Device              : {report['device']}")
    print(f"Context Window      : {report['context_length']}")
    print(f"Total Test Tokens   : {report['total_tokens']:,}")
    print(f"Test Batches        : {report['total_batches']:,}")
    print(f"Loss (Cross Entropy): {report['loss']:.4f}")
    print(f"Perplexity (PPL)    : {report['perplexity']:.4f}")
    print(f"Evaluation Time     : {report['evaluation_time_sec']} sec")
    print(f"Throughput          : {report['tokens_per_sec']:,} tokens/sec")
    print(f"Report Saved To     : \"{report['output_report']}\"")
    print("==================================================\n")


def main(args_list: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="CLI GPT Benchmark Evaluation Entrypoint"
    )
    parser.add_argument(
        "--checkpoint",
        "-c",
        type=str,
        default=None,
        help="Path to trained PyTorch model checkpoint (.pt)",
    )
    parser.add_argument(
        "--tokenizer",
        "-t",
        type=str,
        default="models/tokenizer",
        help="Path to trained tokenizer directory",
    )
    parser.add_argument(
        "--dataset-dir",
        "-d",
        type=str,
        default="data",
        help="Directory containing binary dataset files (data/test.bin, data/validation.bin)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "validation", "val"],
        help="Dataset split to evaluate (default: test)",
    )
    parser.add_argument(
        "--preset",
        "-p",
        type=str,
        default=None,
        help="Model preset architecture ('tiny', 'small', 'medium', 'large'). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=8,
        help="Evaluation batch size (default: 8)",
    )
    parser.add_argument(
        "--context-length",
        "-l",
        type=int,
        default=None,
        help="Context window length (auto-detected if omitted)",
    )
    parser.add_argument(
        "--output-report",
        "-r",
        type=str,
        default="output/test_evaluation_report.json",
        help="Output path for benchmark evaluation report JSON",
    )

    args = parser.parse_args(args_list)

    # 1. Device Selection
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    # 2. Checkpoint Selection
    checkpoint_path = args.checkpoint
    if not checkpoint_path:
        default_ckpts = [
            os.path.join("checkpoints", "best_checkpoint.pt"),
            os.path.join("checkpoints", "best_checkpoint_medium.pt"),
            os.path.join("checkpoints", "best_checkpoint_small.pt"),
            os.path.join("checkpoints", "best_checkpoint_tiny.pt"),
            os.path.join("checkpoints", "latest_checkpoint.pt"),
        ]
        for ckpt in default_ckpts:
            if os.path.exists(ckpt):
                checkpoint_path = ckpt
                break

    if not checkpoint_path or not os.path.exists(checkpoint_path):
        print(f"[Evaluation Error] No checkpoint found. Provide a valid .pt checkpoint via --checkpoint.", file=sys.stderr)
        return 1

    # 3. Load Tokenizer
    if not os.path.exists(args.tokenizer):
        print(f"[Evaluation Error] Tokenizer directory '{args.tokenizer}' not found.", file=sys.stderr)
        return 1
    tokenizer = Tokenizer.load(args.tokenizer)

    # 4. Determine Split File
    split_name = "test" if args.split in ("test",) else "validation"
    target_bin = os.path.join(args.dataset_dir, f"{split_name}.bin")

    # If test.bin does not exist yet, auto-encode test.txt if available
    if not os.path.exists(target_bin) and split_name == "test":
        txt_test = os.path.join("output", "datasets", "txt", "test.txt")
        jsonl_test = os.path.join("output", "datasets", "jsonl", "test.jsonl")
        test_source = txt_test if os.path.exists(txt_test) else (jsonl_test if os.path.exists(jsonl_test) else None)

        if test_source:
            print(f"[Evaluation] 'data/test.bin' not found. Auto-encoding '{test_source}'...")
            from cli.encode_corpus import encode_single_split_file
            encode_single_split_file(test_source, target_bin, tokenizer, split_name="test")

    if not os.path.exists(target_bin):
        print(f"[Evaluation Error] Binary split dataset '{target_bin}' not found.", file=sys.stderr)
        return 1

    # 5. Load Checkpoint State
    print(f"[Evaluation] Loading model checkpoint from '{checkpoint_path}'...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint

    # Auto-detect preset architecture
    preset = args.preset
    context_len = args.context_length

    if not preset:
        ckpt_name = os.path.basename(checkpoint_path).lower()
        if "medium" in ckpt_name or "base" in ckpt_name:
            preset = "medium"
        elif "small" in ckpt_name:
            preset = "small"
        elif "large" in ckpt_name:
            preset = "large"
        else:
            preset = "tiny"

    if not context_len:
        context_len = 1024 if preset in ("medium", "base", "large") else 512

    # Instantiate Model
    model_config = get_preset(preset, vocab_size=len(tokenizer.vocab), context_length=context_len)
    model = GPTModel(model_config).to(device)
    model.load_state_dict(state_dict)

    # Prepare DataModule & DataLoader
    dl_config = TrainingConfig(
        batch_size=args.batch_size,
        context_length=context_len,
        device=device,
    )
    datamodule = GPTDataModule(dataset_dir=args.output if args.dataset_dir != "data" else args.dataset_dir, config=dl_config)
    
    # Select appropriate dataloader
    if split_name == "test":
        eval_loader = datamodule.test_dataloader()
        if eval_loader is None:
            # Fallback direct loader initialization
            from llm.dataset.dataset import GPTDataset
            from llm.dataloader.dataloader import GPTDataLoader
            meta_path = os.path.join(args.dataset_dir, "metadata.json")
            ds = GPTDataset(target_bin, metadata_path=meta_path, context_length=context_len)
            eval_loader = GPTDataLoader(ds, config=dl_config, shuffle=False)
    else:
        eval_loader = datamodule.val_dataloader()

    loss_fn = GPTCrossEntropyLoss()

    print(f"[Evaluation] Starting benchmark evaluation pass on {len(eval_loader):,} batches ({split_name.upper()} split)...")
    start_time = time.time()

    loss_val, ppl_val = Evaluator.evaluate(
        model=model,
        dataloader=eval_loader,
        loss_fn=loss_fn,
        device=device,
    )

    elapsed = max(0.001, round(time.time() - start_time, 4))
    total_tokens = len(eval_loader) * args.batch_size * context_len
    tokens_per_sec = round(total_tokens / elapsed)

    report = {
        "checkpoint_path": checkpoint_path,
        "tokenizer_path": args.tokenizer,
        "split": split_name,
        "preset": preset,
        "device": device,
        "context_length": context_len,
        "batch_size": args.batch_size,
        "total_batches": len(eval_loader),
        "total_tokens": total_tokens,
        "loss": round(float(loss_val), 4),
        "perplexity": round(float(ppl_val), 4),
        "evaluation_time_sec": elapsed,
        "tokens_per_sec": tokens_per_sec,
        "output_report": args.output_report,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }

    # Save Report
    os.makedirs(os.path.dirname(os.path.abspath(args.output_report)), exist_ok=True)
    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Update model manifest with test evaluation results if available
    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    manifest_path = os.path.join(ckpt_dir, "model_manifest.json")
    if not os.path.exists(manifest_path):
        manifest_path = os.path.join(ckpt_dir, "manifest", "model_manifest.json")
    if os.path.exists(manifest_path) and split_name == "test":
        try:
            from llm.trainer.manifest_generator import ManifestGenerator
            mg = ManifestGenerator(output_dir=ckpt_dir)
            mg.update_test_evaluation(
                test_loss=float(loss_val),
                test_perplexity=float(ppl_val),
                test_token_count=total_tokens,
                evaluation_duration_seconds=elapsed,
            )
        except Exception as e:
            print(f"[Evaluation] Note: Could not update manifest: {e}")

    print_evaluation_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
