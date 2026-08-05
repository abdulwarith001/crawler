#!/usr/bin/env python3
"""
CLI Dataset Inspector tool for inspecting binary GPT datasets and previewing training samples.

Usage example:
    python inspect_dataset.py \
        --dataset data/train.bin \
        --metadata data/metadata.json \
        --context-length 512 \
        --samples 3 \
        --tokenizer models/tokenizer \
        --decode
"""

import argparse
import sys
from typing import List, Optional

from llm.dataset.dataset import GPTDataset
from llm.dataset.dataset_builder import DatasetBuilder
from llm.dataset.exceptions import DatasetError
from llm.tokenizer.tokenizer import Tokenizer


def preview_sample(
    sample_idx: int,
    sample: dict,
    tokenizer: Optional[Tokenizer] = None,
    decode: bool = False,
) -> None:
    """
    Print a detailed preview of a single training sample (input_ids and shifted labels).
    """
    x = sample["input_ids"]
    y = sample["labels"]

    # Handle both PyTorch Tensors and NumPy arrays
    x_list = x.tolist() if hasattr(x, "tolist") else list(x)
    y_list = y.tolist() if hasattr(y, "tolist") else list(y)

    print("\n" + "=" * 70)
    print(f"  SAMPLE INDEX #{sample_idx:,}")
    print("=" * 70)
    print(f"Input IDs (x)  [len={len(x_list)}]: {x_list[:15]}...")
    print(f"Labels    (y)  [len={len(y_list)}]: {y_list[:15]}...")

    # Shifted target verification check
    shifted_match = x_list[1:] == y_list[:-1]
    print(f"Shifted Match  : {'✓ Valid (y is x shifted by 1 token)' if shifted_match else '❌ Invalid'}")

    if decode and tokenizer is not None:
        try:
            x_text = tokenizer.decode(x_list, skip_special_tokens=False)
            y_text = tokenizer.decode(y_list, skip_special_tokens=False)
            print("-" * 70)
            print("DECODED INPUT TEXT (x):")
            print(repr(x_text[:300]) + ("..." if len(x_text) > 300 else ""))
            print("-" * 70)
            print("DECODED LABEL TEXT (y):")
            print(repr(y_text[:300]) + ("..." if len(y_text) > 300 else ""))
        except Exception as e:
            print(f"Decoding warning: {e}")

    print("=" * 70)


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(
        description="CLI Dataset Inspector & Sample Preview Tool"
    )
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        default="data/train.bin",
        help="Path to binary dataset file (default: data/train.bin)",
    )
    parser.add_argument(
        "--metadata",
        "-m",
        type=str,
        default="data/metadata.json",
        help="Path to dataset metadata manifest (default: data/metadata.json)",
    )
    parser.add_argument(
        "--context-length",
        "-l",
        type=int,
        default=512,
        help="Context window length L (default: 512)",
    )
    parser.add_argument(
        "--stride",
        "-s",
        type=int,
        default=None,
        help="Stride step size (default: equal to context_length)",
    )
    parser.add_argument(
        "--samples",
        nargs="?",
        const=3,
        type=int,
        default=3,
        help="Number of sample previews to display (default: 3)",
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

    args = parser.parse_args(args_list)

    tokenizer: Optional[Tokenizer] = None
    if args.decode or args.tokenizer:
        tok_dir = args.tokenizer or "models/tokenizer"
        try:
            tokenizer = Tokenizer.load(tok_dir)
        except Exception as e:
            print(f"Warning: Could not load tokenizer from '{tok_dir}': {e}", file=sys.stderr)

    try:
        with GPTDataset(
            file_path=args.dataset,
            metadata_path=args.metadata,
            context_length=args.context_length,
            stride=args.stride,
            return_tensors="np",  # Use numpy arrays for fast inspection
        ) as dataset:

            stats = DatasetBuilder.compute_stats(dataset, batch_size=32)
            report = DatasetBuilder.format_report(stats)
            print(report)

            num_previews = min(args.samples, len(dataset))
            print(f"\nPreviewing {num_previews} Training Samples:\n")

            for i in range(num_previews):
                sample = dataset[i]
                preview_sample(i, sample, tokenizer=tokenizer, decode=args.decode)

    except DatasetError as e:
        print(f"Error inspecting dataset: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
