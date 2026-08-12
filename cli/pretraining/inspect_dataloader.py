#!/usr/bin/env python3
"""
CLI DataLoader Inspector tool for inspecting GPTDataLoaders, benchmarking throughput, and previewing mini-batches.

Usage example:
    python inspect_dataloader.py \
        --dataset data \
        --batch-size 32 \
        --context-length 512 \
        --batches 3 \
        --tokenizer models/tokenizer \
        --decode
"""

import argparse
import os
import sys
import time
from typing import Any, List, Optional

import torch

from llm.dataloader.benchmark import DataLoaderBenchmark
from llm.dataloader.config import TrainingConfig
from llm.dataloader.datamodule import GPTDataModule
from llm.dataloader.exceptions import DataLoaderError
from llm.dataloader.prefetcher import DevicePrefetcher
from llm.tokenizer.tokenizer import Tokenizer


def print_dataloader_report(module: GPTDataModule, loader_len: int, device_str: str) -> None:
    """
    Print Phase 11 GPT DATALOADER REPORT.
    """
    config = module.config
    tokens_per_batch = config.batch_size * config.context_length

    print("\n==================================================")
    print("              GPT DATALOADER REPORT               ")
    print("==================================================")
    print(f"Dataset Path        : {module.dataset_dir}")
    print(f"Batch Size (B)      : {config.batch_size}")
    print(f"Context Length (L)  : {config.context_length}")
    print(f"Tokens / Batch      : {tokens_per_batch:,}")
    print(f"Total Batches / Ep  : {loader_len:,}")
    print(f"Worker Processes    : {config.num_workers}")
    print(f"Shuffle Enabled     : {config.shuffle}")
    print(f"Pinned Memory       : {config.pin_memory}")
    print(f"Persistent Workers  : {config.persistent_workers}")
    print(f"Prefetch Factor     : {config.prefetch_factor}")
    print(f"Execution Device    : {device_str}")
    print("==================================================\n")


def preview_batch(
    batch_idx: int,
    batch: Any,
    tokenizer: Optional[Tokenizer] = None,
    decode: bool = False,
) -> None:
    """
    Print inspection summary for a single mini-batch.
    """
    x = batch.input_ids
    y = batch.labels

    min_id = int(x.min().item())
    max_id = int(x.max().item())
    eos_count = int((x == 3).sum().item())

    # Shifted match verification check
    shifted_match = torch.equal(x[:, 1:], y[:, :-1])

    print(f"======================================================================")
    print(f"  BATCH INDEX #{batch_idx:,}")
    print(f"======================================================================")
    print(f"Input Shape (x)   : {tuple(x.shape)}")
    print(f"Label Shape (y)   : {tuple(y.shape)}")
    print(f"Tensor Dtype      : {x.dtype}")
    print(f"Tensor Device     : {batch.device}")
    print(f"Min / Max Token ID: {min_id} / {max_id}")
    print(f"EOS Token Count   : {eos_count}")
    print(f"Shifted Match     : {'✓ Valid (y is x shifted by 1 token)' if shifted_match else '❌ Invalid'}")

    if decode and tokenizer is not None:
        try:
            # Decode sample 0 of the mini-batch
            sample_0_x = x[0].tolist()
            decoded_text = tokenizer.decode(sample_0_x, skip_special_tokens=False)
            print("-" * 70)
            print("DECODED SAMPLE #0 IN BATCH:")
            print(repr(decoded_text[:250]) + ("..." if len(decoded_text) > 250 else ""))
        except Exception as e:
            print(f"Decoding warning: {e}")

    print("======================================================================\n")


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(
        description="CLI GPT DataLoader Inspector & Benchmark Profiler"
    )
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        default="data",
        help="Path to dataset directory containing train.bin and metadata.json (default: data)",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=32,
        help="Mini-batch size (default: 32)",
    )
    parser.add_argument(
        "--context-length",
        "-l",
        type=int,
        default=512,
        help="Context window length L (default: 512)",
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=0,
        help="Number of background data loader worker processes (default: 0)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target execution device ('auto', 'cuda', 'mps', 'cpu') (default: auto)",
    )
    parser.add_argument(
        "--batches",
        nargs="?",
        const=3,
        type=int,
        default=3,
        help="Number of mini-batches to preview (default: 3)",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Path to trained tokenizer model directory (for text decoding)",
    )
    parser.add_argument(
        "--decode",
        action="store_true",
        help="Decode token IDs into readable text preview",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run throughput performance benchmark over 50 batches",
    )

    args = parser.parse_args(args_list)

    config = TrainingConfig(
        batch_size=args.batch_size,
        context_length=args.context_length,
        num_workers=args.workers,
        device=args.device,
    )

    tokenizer: Optional[Tokenizer] = None
    if args.decode or args.tokenizer:
        tok_dir = args.tokenizer or "models/tokenizer"
        try:
            tokenizer = Tokenizer.load(tok_dir)
        except Exception as e:
            print(f"Warning: Could not load tokenizer from '{tok_dir}': {e}", file=sys.stderr)

    try:
        with GPTDataModule(dataset_dir=args.dataset, config=config) as module:
            train_loader = module.train_dataloader()
            prefetcher = DevicePrefetcher(loader=train_loader, device=config.resolved_device)

            print_dataloader_report(module, len(train_loader), str(prefetcher.device))

            num_previews = min(args.batches, len(train_loader))
            print(f"Previewing {num_previews} Mini-Batches:\n")

            prefetcher_iter = iter(prefetcher)
            for i in range(num_previews):
                batch = next(prefetcher_iter)
                preview_batch(i, batch, tokenizer=tokenizer, decode=args.decode)

            if args.benchmark:
                print("Running DataLoader Performance Benchmark (50 batches)...")
                metrics = DataLoaderBenchmark.run_benchmark(prefetcher, num_batches=50)
                print("\n==================================================")
                print("           DATALOADER BENCHMARK REPORT            ")
                print("==================================================")
                print(f"Batches Processed   : {metrics['num_batches']}")
                print(f"Total Tokens        : {metrics['total_tokens']:,}")
                print(f"Elapsed Time        : {metrics['elapsed_seconds']} sec")
                print(f"Batches / Second    : {metrics['batches_per_second']:,}")
                print(f"Samples / Second    : {metrics['samples_per_second']:,}")
                print(f"Tokens / Second     : {metrics['tokens_per_second']:,}")
                print(f"Avg Batch Latency   : {metrics['average_batch_latency_ms']} ms")
                print(f"Peak RAM Footprint  : {metrics['peak_memory_mb']} MB")
                print("==================================================\n")

    except DataLoaderError as e:
        print(f"Error inspecting dataloader: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
