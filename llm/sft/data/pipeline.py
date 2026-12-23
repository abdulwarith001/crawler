"""
Master SFT Data Pipeline Coordinator.

Orchestrates:
1. Source Acquisition & Raw Cache (with Evaluation Isolation enforcement)
2. Generic Schema Adaptation
3. Conservative Normalization & Quality Evaluation
4. Global Multi-Level Deduplication
5. Modular Multi-Method Benchmark Contamination Filtering
6. Persistent Candidate Pool Storage
7. Deterministic Mixture Sampling (Exact Allocation)
8. Dataset Contract Validation (Hard Invariant Enforcement)
9. Group-Aware Train/Validation Splitting
10. Export to Canonical JSONL & Manifest Generation
"""

from collections import defaultdict
import json
import os
import time
from typing import Any, Dict, List, Optional

from llm.sft.data.adapters.registry import get_adapter
from llm.sft.data.cache import RawCacheManager
from llm.sft.data.candidate_pool import CandidatePoolManager
from llm.sft.data.classification.pillar_classifier import PillarClassifier
from llm.sft.data.config import SFTDataPipelineConfig
from llm.sft.data.contamination.detector import ContaminationDetector
from llm.sft.data.contract import DatasetContractValidator
from llm.sft.data.dedup.engine import SFTDedupEngine
from llm.sft.data.manifest import ManifestGenerator
from llm.sft.data.models import SFTSample, PillarType
from llm.sft.data.quality.quality_engine import QualityEngine
from llm.sft.data.sampling.sampler import MixtureSampler
from llm.sft.data.splitting.splitter import LeakageSafeSplitter


class SFTPipelineCoordinator:
    """
    Master coordinator for end-to-end production SFT data engineering.
    """

    def __init__(self, config: SFTDataPipelineConfig) -> None:
        self.config = config
        self.cache_mgr = RawCacheManager(cache_dir=config.cache_dir)
        self.quality_engine = QualityEngine(config=config.quality, normalize_config=config.normalize)
        self.dedup_engine = SFTDedupEngine(config=config.dedup)
        self.contamination_detector = ContaminationDetector(config=config.contamination)
        self.contract_validator = DatasetContractValidator(config=config)
        self.candidate_pool_mgr = CandidatePoolManager(curated_dir=config.curated_dir)
        self.sampler = MixtureSampler(config=config)
        self.splitter = LeakageSafeSplitter(validation_ratio=config.validation_split, seed=config.seed)
        self.manifest_gen = ManifestGenerator(config=config)

    def fetch_sources(self, force: bool = False) -> Dict[str, str]:
        """Stage 1: Acquire and cache all configured raw source datasets with isolation enforcement."""
        # 1. Enforce evaluation source isolation before any acquisition
        all_sources = []
        for p_cfg in self.config.pillars.values():
            all_sources.extend(p_cfg.sources)
        self.contamination_detector.validate_evaluation_isolation(all_sources)

        acquired = {}
        for p_name, p_cfg in self.config.pillars.items():
            for src in p_cfg.sources:
                try:
                    path = self.cache_mgr.acquire_source(src, force=force)
                    acquired[src.name] = path
                except Exception as e:
                    print(f"❌ [Pipeline] Failed to acquire source '{src.name}': {e}")
                    raise
        return acquired

    def curate_candidate_pools(self, limit_per_source: Optional[int] = None, force_rebuild: bool = False) -> Dict[PillarType, List[SFTSample]]:
        """Stage 2-6: Adapt, normalize, filter, globally deduplicate and index into Candidate Pools."""
        candidates_by_pillar: Dict[PillarType, List[SFTSample]] = defaultdict(list)
        curation_stats: Dict[str, Any] = {
            "raw_records_processed": 0,
            "structurally_adapted": 0,
            "quality_accepted": 0,
            "quality_rejected": defaultdict(int),
            "contaminated_rejected": 0,
            "retained_unique_candidates": 0,
        }

        print("\n================================================================")
        print("  🔄 [SFT Data Platform] Curating Candidate Pools...")
        print("================================================================")

        for p_name, p_cfg in self.config.pillars.items():
            for src in p_cfg.sources:
                cached_path = self.cache_mgr.acquire_source(src, force=False)
                adapter = get_adapter(src.adapter)

                print(f"⚡ [Curate] Processing '{src.name}' ({src.adapter} adapter, pillar: {src.pillar})...")
                record_stream = self.cache_mgr.stream_records(cached_path, src.format, limit=limit_per_source)

                source_accepted = 0
                for raw_rec in record_stream:
                    curation_stats["raw_records_processed"] += 1
                    sample = adapter.adapt_record(
                        raw_record=raw_rec,
                        source_name=src.name,
                        pillar=src.pillar,  # type: ignore
                        capabilities=src.capabilities,
                        source_dataset=src.url or src.file_path or src.name,
                        dataset_revision=src.dataset_revision,
                        config_hash=self.config.config_hash,
                    )
                    if sample is None:
                        continue
                    curation_stats["structurally_adapted"] += 1

                    # 1. Structural validation, boilerplate normalization & quality scoring
                    is_valid, reject_reason = self.quality_engine.evaluate_sample(sample)
                    if not is_valid:
                        curation_stats["quality_rejected"][reject_reason] += 1
                        continue
                    curation_stats["quality_accepted"] += 1

                    # 2. Contamination filter against benchmarks
                    is_contaminated, contam_reason = self.contamination_detector.is_contaminated(sample)
                    if is_contaminated:
                        curation_stats["contaminated_rejected"] += 1
                        continue

                    # 3. Global multi-level deduplication
                    is_unique, dedup_reason = self.dedup_engine.process_sample(sample)
                    if not is_unique:
                        continue

                    # 4. Classify capabilities & register in candidate pool
                    PillarClassifier.classify_and_tag(sample)
                    candidates_by_pillar[sample.pillar].append(sample)
                    curation_stats["retained_unique_candidates"] += 1
                    source_accepted += 1

                    if source_accepted >= src.max_quota:
                        print(f"ℹ️ [Curate] Source '{src.name}' reached quota limit ({src.max_quota:,}).")
                        break

                print(f"   -> Retained {source_accepted:,} unique candidates for source '{src.name}'")

        # Save candidates to persistent disk cache
        self.candidate_pool_mgr.save_candidates(candidates_by_pillar)
        return candidates_by_pillar

    def run_full_pipeline(self, target_examples: Optional[int] = None, limit_per_source: Optional[int] = None) -> Dict[str, Any]:
        """
        Execute full end-to-end build:
        Acquire -> Curate -> Sample Mixture -> Contract Validation -> Leakage-Safe Split -> Export -> Manifest.
        """
        start_time = time.time()
        target_size = target_examples or self.config.target_examples

        print("================================================================")
        print(f"  🚀 SFT DATA PIPELINE: Building Target Dataset ({target_size:,} Samples)")
        print(f"  Config: '{self.config.config_hash}' | Seed: {self.config.seed}")
        print("================================================================\n")

        # 1. Ingest / Acquire with isolation validation
        self.fetch_sources()

        # 2. Curate Candidate Pools
        candidates_by_pillar = self.curate_candidate_pools(limit_per_source=limit_per_source)

        # 3. Deterministic Mixture Sampling
        print("\n================================================================")
        print(f"  🎯 [SFT Data Platform] Sampling Mixture ({target_size:,} target)...")
        print("================================================================")
        selected_samples, sampling_report = self.sampler.sample_mixture(
            candidates_by_pillar=candidates_by_pillar,
            target_total=target_size,
        )

        # 4. Production Dataset Contract Validation (Hard Invariants)
        print("\n================================================================")
        print("  🛡️  [SFT Data Platform] Enforcing Dataset Contract Invariants...")
        print("================================================================")
        contract_report = self.contract_validator.validate_samples(
            samples=selected_samples,
            target_total=target_size,
            is_final=True,
            allow_shortfall=bool(sampling_report.get("shortfalls")),
        )
        print(f"✅ [Contract] Invariants verified successfully across {len(selected_samples):,} records.")

        # 5. Group-Aware Deterministic Train / Validation / Test Split
        test_ratio = float(getattr(self.config, "test_split", 0.05) or 0.0)
        val_ratio = float(self.config.validation_split)
        train_pct = int(round((1.0 - val_ratio - test_ratio) * 100))
        val_pct = int(round(val_ratio * 100))
        test_pct = int(round(test_ratio * 100))
        print("\n================================================================")
        print(f"  ✂️  [SFT Data Platform] Splitting {train_pct}/{val_pct}/{test_pct} Train/Val/Test...")
        print("================================================================")
        train_pool, val_samples, split_stats = self.splitter.split_dataset(selected_samples)

        test_samples = []
        if test_ratio > 0.0 and len(train_pool) > 1:
            # Carve held-out test split deterministically from remaining train_pool (never seen during training/val)
            from llm.sft.data.splitting.splitter import GroupAwareSplitter
            adjusted_test_ratio = min(0.5, test_ratio / max(1e-6, 1.0 - val_ratio))
            test_splitter = GroupAwareSplitter(val_ratio=adjusted_test_ratio, seed=self.config.seed + 1)
            train_samples, test_samples, _ = test_splitter.split_dataset(train_pool)
        else:
            train_samples = train_pool

        # 6. Export final canonical JSONL datasets
        os.makedirs(self.config.output_dir, exist_ok=True)
        train_path = os.path.join(self.config.output_dir, "train.jsonl")
        val_path = os.path.join(self.config.output_dir, "validation.jsonl")
        test_path = os.path.join(self.config.output_dir, "test.jsonl")

        with open(train_path, "w", encoding="utf-8") as f:
            for s in train_samples:
                f.write(json.dumps(s.to_training_dict()) + "\n")

        with open(val_path, "w", encoding="utf-8") as f:
            for s in val_samples:
                f.write(json.dumps(s.to_training_dict()) + "\n")

        if test_samples:
            with open(test_path, "w", encoding="utf-8") as f:
                for s in test_samples:
                    f.write(json.dumps(s.to_training_dict()) + "\n")

        print(f"💾 [Export] Wrote {len(train_samples):,} training records -> '{train_path}'")
        print(f"💾 [Export] Wrote {len(val_samples):,} validation records -> '{val_path}'")
        if test_samples:
            print(f"💾 [Export] Wrote {len(test_samples):,} held-out test records -> '{test_path}'")

        # 7. Generate Manifest and Dataset Card
        manifest = self.manifest_gen.generate_manifest(
            train_samples=train_samples,
            val_samples=val_samples,
            curation_stats={"candidate_pool_counts": self.candidate_pool_mgr.get_pool_counts()},
            dedup_stats=self.dedup_engine.stats.to_dict(),
            sampling_stats=sampling_report,
        )
        self.manifest_gen.save_manifest_and_card(output_dir=self.config.output_dir, manifest=manifest)

        elapsed = time.time() - start_time
        print(f"\n✨ SFT Data Pipeline Completed Successfully in {elapsed:.2f}s!")
        return manifest
