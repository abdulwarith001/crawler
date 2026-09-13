#!/usr/bin/env python3
"""
CLI Stage: Acquire and Cache Raw SFT Source Datasets.
"""

import argparse
import os
import sys
from typing import List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llm.config.yaml_config import resolve_yaml_path
from llm.sft.data.config import SFTDataPipelineConfig
from llm.sft.data.cache import RawCacheManager


def main(args_list: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and Cache Raw SFT Sources")
    parser.add_argument("--config", "-cfg", type=str, default="config/yaml/sft/sft_data.yaml")
    parser.add_argument("--force", action="store_true", default=False, help="Force redownload")
    args = parser.parse_args(args_list)

    cfg_path = resolve_yaml_path(args.config, subfolder="sft")
    if not os.path.exists(cfg_path):
        print(f"❌ Config file '{args.config}' not found.")
        return 1

    config = SFTDataPipelineConfig.load(cfg_path)
    cache_mgr = RawCacheManager(cache_dir=config.cache_dir)

    print("📥 [Fetch] Acquiring raw SFT source datasets...")
    for p_name, p_cfg in config.pillars.items():
        for src in p_cfg.sources:
            try:
                path = cache_mgr.acquire_source(src, force=args.force)
                meta = cache_mgr.get_cached_metadata(src.name)
                size_mb = (meta.size_bytes / (1024*1024)) if meta else (os.path.getsize(path)/(1024*1024))
                print(f"  ✅ '{src.name}' ({src.pillar}) -> {path} ({size_mb:.2f} MB)")
            except Exception as e:
                print(f"  ❌ Error fetching '{src.name}': {e}")
                return 1

    print("\n✨ All raw SFT sources successfully acquired and cached!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
