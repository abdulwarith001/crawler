#!/usr/bin/env python3
"""
CLI Master Entrypoint for Building the Production SFT Instruction Dataset.

Usage:
    # 1. Standard build (50,000 samples from config/yaml/sft_data.yaml):
    python -m cli.sft.build_dataset

    # 2. Fast slice for testing (1,000 samples):
    python -m cli.sft.build_dataset --target 1000 --limit-per-source 500

    # 3. Custom YAML configuration:
    python -m cli.sft.build_dataset --config config/yaml/sft_data.yaml
"""

import argparse
import os
import sys
from typing import List, Optional

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llm.config.yaml_config import resolve_yaml_path
from llm.sft.data.config import SFTDataPipelineConfig
from llm.sft.data.pipeline import SFTPipelineCoordinator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Production Multi-Pillar SFT Instruction Dataset")
    parser.add_argument(
        "--config",
        "-cfg",
        type=str,
        default="config/yaml/sft/sft_data.yaml",
        help="Path to SFT data YAML configuration (default: config/yaml/sft/sft_data.yaml)",
    )
    parser.add_argument(
        "--target",
        "-t",
        type=int,
        default=None,
        help="Override target total sample count (e.g. 1000 or 50000)",
    )
    parser.add_argument(
        "--limit-per-source",
        "-l",
        type=int,
        default=None,
        help="Limit raw records ingested per source (useful for fast development)",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=None,
        help="Random seed for deterministic sampling and splitting",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        default=False,
        help="Force redownloading all raw source datasets even if cached",
    )
    return parser


def main(args_list: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(args_list)

    cfg_path = resolve_yaml_path(args.config, subfolder="sft")
    if not os.path.exists(cfg_path):
        print(f"❌ Configuration file '{args.config}' not found.")
        return 1

    print(f"📄 Loading SFT Data configuration from '{cfg_path}'...")
    config = SFTDataPipelineConfig.load(cfg_path)

    if args.seed is not None:
        config.seed = args.seed
    if args.target is not None:
        config.target_examples = args.target

    coordinator = SFTPipelineCoordinator(config=config)

    try:
        coordinator.run_full_pipeline(
            target_examples=args.target,
            limit_per_source=args.limit_per_source,
        )
        return 0
    except Exception as e:
        print(f"\n❌ SFT Dataset Build Failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
