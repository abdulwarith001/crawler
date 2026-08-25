"""
DPO Multi-Pillar Data Engineering Pipeline.

Orchestrates loading, adapter aggregation, strict 3rd-party identity scrubbing,
filtering, deduplication, pillar weighting, splitting, and exporting.
"""

import json
import os
from typing import Any, Dict, List, Optional
from llm.dpo.data.models import DPOPreferencePair
from llm.dpo.data.adapters import (
    BaseDPOAdapter,
    LocalJSONLDPOAdapter,
    SyntheticSeedDPOAdapter,
    HuggingFaceDPOAdapter,
    NylonIdentityDPOAdapter,
)
from llm.dpo.data.dedup import DPODeduplicator, DPOIdentityFilter
from llm.dpo.data.splitting import DPOSplitter
from llm.dpo.data.manifest import DPODatasetManifestManager


class DPODataPipeline:
    """
    Production pipeline for building and validating Stage 3 DPO preference datasets.
    """

    def __init__(
        self,
        output_dir: str = "data/dpo",
        train_split: float = 0.9,
        seed: int = 42,
        filter_competitor_identity: bool = True,
    ) -> None:
        self.output_dir = output_dir
        self.train_split = train_split
        self.seed = seed
        self.filter_competitor_identity = filter_competitor_identity

        self.sources: List[Dict[str, Any]] = []
        self.deduplicator = DPODeduplicator(filter_competitor_identity=filter_competitor_identity)
        self.splitter = DPOSplitter(train_ratio=train_split, seed=seed)
        self.manifest_manager = DPODatasetManifestManager()

    def add_source(
        self,
        adapter: BaseDPOAdapter,
        pillar: str = "general",
        max_quota: Optional[int] = None,
    ) -> "DPODataPipeline":
        self.sources.append({
            "adapter": adapter,
            "pillar": pillar,
            "max_quota": max_quota,
        })
        return self

    def add_huggingface_source(
        self,
        dataset_name: str,
        split: str = "train",
        domain: str = "general",
        name: str = "hf_dpo",
        max_quota: Optional[int] = None,
    ) -> "DPODataPipeline":
        adapter = HuggingFaceDPOAdapter(dataset_name=dataset_name, split=split, domain=domain, name=name)
        return self.add_source(adapter, pillar=domain, max_quota=max_quota)

    def add_local_source(
        self,
        file_path: str,
        domain: str = "general",
        max_quota: Optional[int] = None,
    ) -> "DPODataPipeline":
        adapter = LocalJSONLDPOAdapter(file_path=file_path, domain=domain)
        return self.add_source(adapter, pillar=domain, max_quota=max_quota)

    def run(self, max_pairs: Optional[int] = None) -> str:
        """
        Execute the full DPO multi-pillar data engineering pipeline.
        """
        os.makedirs(self.output_dir, exist_ok=True)
        print("=" * 75)
        print("       🚀 EXECUTING STAGE 3 DPO MULTI-PILLAR DATA PLATFORM")
        print("=" * 75)

        if not self.sources:
            print("[DPO Pipeline] No sources registered. Adding synthetic fallback...")
            self.add_source(SyntheticSeedDPOAdapter(), pillar="synthetic")

        # 0. Always inject Nylon Identity Anchor Pairs (Created by Abdulwarith)
        raw_pairs: List[DPOPreferencePair] = []
        identity_adapter = NylonIdentityDPOAdapter()
        identity_pairs = identity_adapter.load_pairs()
        print(f"  • Injected {len(identity_pairs)} Nylon V1 Identity Anchor Pairs [Created by Abdulwarith]")
        raw_pairs.extend(identity_pairs)

        # 1. Ingestion across all registered pillar sources
        for src in self.sources:
            adapter = src["adapter"]
            pillar = src["pillar"]
            quota = src["max_quota"]
            loaded = adapter.load_pairs(max_quota=quota)
            print(f"  • Ingested {len(loaded):,} pairs from {adapter.__class__.__name__} [Pillar: {pillar}]")
            raw_pairs.extend(loaded)

        if not raw_pairs:
            raw_pairs = SyntheticSeedDPOAdapter().load_pairs()

        # 2. Strict Competitor Identity Scrubbing & Global Deduplication
        print("\n[DPO Pipeline] Applying strict 3rd-party identity scrubber and deduplication...")
        deduped_pairs, duplicates_removed, identity_leaks_removed = self.deduplicator.deduplicate(raw_pairs)
        print(f"  • Deduplication removed {duplicates_removed:,} duplicate prompts.")
        print(f"  • Identity Scrubber filtered out {identity_leaks_removed:,} competitor AI self-identifications.")
        print(f"  • Remaining Clean Pairs: {len(deduped_pairs):,}")

        if max_pairs is not None and len(deduped_pairs) > max_pairs:
            deduped_pairs = deduped_pairs[:max_pairs]
            print(f"  • Capped to final target of {max_pairs:,} pairs.")

        # 3. Deterministic Train/Val Splitting
        train_pairs, val_pairs = self.splitter.split(deduped_pairs)

        # 4. Export to JSONL
        train_path = os.path.join(self.output_dir, "train.jsonl")
        val_path = os.path.join(self.output_dir, "val.jsonl")

        with open(train_path, "w", encoding="utf-8") as f:
            for p in train_pairs:
                f.write(json.dumps(p.to_dict()) + "\n")

        with open(val_path, "w", encoding="utf-8") as f:
            for p in val_pairs:
                f.write(json.dumps(p.to_dict()) + "\n")

        # 5. Manifest Generation
        manifest = self.manifest_manager.generate_manifest(
            dataset_name="dpo_preference_v1",
            train_path=train_path,
            val_path=val_path,
            train_pairs=train_pairs,
            val_pairs=val_pairs,
        )
        manifest_path = self.manifest_manager.save_manifest(manifest, self.output_dir)

        print("\n[DPO Pipeline] Summary:")
        print(f"  Total Clean Pairs Exported : {len(deduped_pairs):,}")
        print(f"  Train Set ({self.train_split:.0%})             : {len(train_pairs):,} -> {train_path}")
        print(f"  Val Set ({1-self.train_split:.0%})               : {len(val_pairs):,} -> {val_path}")
        print(f"  Dataset Manifest           : {manifest_path}")
        print("=" * 75)
        return manifest_path
