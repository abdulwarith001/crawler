#!/usr/bin/env python3
"""
CLI Tool: Build Stage 3 Multi-Pillar DPO Preference Dataset from YAML Config.

Usage:
    PYTHONPATH=. python3 cli/dpo/data/build_dataset.py --config config/yaml/dpo_data.yaml
    PYTHONPATH=. python3 cli/dpo/data/build_dataset.py --config config/yaml/dpo_data.yaml --max_pairs 100000
"""

import argparse
import os
import sys
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llm.dpo.data.pipeline import DPODataPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Build Stage 3 DPO Preference Dataset")
    parser.add_argument("--config", type=str, default="config/yaml/dpo/dpo_data.yaml", help="Path to DPO data YAML config")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output directory")
    parser.add_argument("--train_split", type=float, default=None, help="Override train split ratio")
    parser.add_argument("--max_pairs", "--target", type=int, dest="max_pairs", default=None, help="Override maximum pairs target")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    return parser.parse_args()


from llm.config.yaml_config import resolve_yaml_path


def main():
    args = parse_args()

    cfg_path = resolve_yaml_path(args.config, subfolder="dpo")

    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    output_dir = args.output_dir or cfg.get("output_dir", "data/dpo")
    validation_split = cfg.get("validation_split", 0.10)
    train_split = args.train_split or (1.0 - validation_split)
    seed = args.seed or cfg.get("seed", 42)
    max_pairs = args.max_pairs or cfg.get("target_pairs", cfg.get("max_pairs", 100000))

    filter_cfg = cfg.get("filters", {})
    pipeline = DPODataPipeline(
        output_dir=output_dir,
        train_split=train_split,
        seed=seed,
        filter_competitor_identity=filter_cfg.get("filter_competitor_identity", True),
    )

    pillars = cfg.get("pillars", {})
    if pillars:
        for pillar_name, pillar_info in pillars.items():
            sources = pillar_info.get("sources", [])
            for src in sources:
                dataset_name = src.get("dataset_name")
                split = src.get("split", "train")
                quota = src.get("max_quota")
                src_format = src.get("format", "hf_dpo")

                if src_format == "hf_dpo" and dataset_name:
                    pipeline.add_huggingface_source(
                        dataset_name=dataset_name,
                        split=split,
                        domain=pillar_name,
                        name=src.get("name", dataset_name),
                        max_quota=quota,
                    )
                elif src_format == "nylon_identity":
                    from llm.dpo.data.adapters import NylonIdentityDPOAdapter
                    pipeline.add_source(
                        NylonIdentityDPOAdapter(),
                        pillar=pillar_name,
                        max_quota=quota or 350,
                    )
                elif src_format == "nylon_safety":
                    from llm.dpo.data.adapters import NylonSafetyDPOAdapter
                    pipeline.add_source(
                        NylonSafetyDPOAdapter(),
                        pillar=pillar_name,
                        max_quota=quota or 500,
                    )
                elif src_format == "local" and src.get("file_path"):
                    pipeline.add_local_source(
                        file_path=src["file_path"],
                        domain=pillar_name,
                        max_quota=quota,
                    )
    else:
        # Fallback to legacy single sources format
        sources = cfg.get("sources", {})
        for src_key, src_val in sources.items():
            if isinstance(src_val, dict) and src_val.get("enabled", False):
                dataset_name = src_val.get("dataset_name")
                split = src_val.get("split", "train")
                if dataset_name:
                    pipeline.add_huggingface_source(
                        dataset_name=dataset_name,
                        split=split,
                        domain=src_key,
                        name=src_key,
                    )

    pipeline.run(max_pairs=max_pairs)


if __name__ == "__main__":
    main()
