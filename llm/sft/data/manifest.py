"""
SFT Manifest & Dataset Card Generator.

Calculates accurate token statistics across pillars, sources, and splits using
the project's actual Tokenizer, generating full provenance manifests and audit cards.
"""

from collections import defaultdict
import datetime
import hashlib
import json
import os
from typing import Any, Dict, List, Optional
import numpy as np

from llm.sft.data.config import SFTDataPipelineConfig
from llm.sft.data.models import SFTSample
from llm.tokenizer.tokenizer import Tokenizer


class ManifestGenerator:
    """
    Computes exact Tokenizer statistics, artifact hashes, and exports dataset manifest & summary card.
    """

    def __init__(self, config: SFTDataPipelineConfig) -> None:
        self.config = config
        self.tokenizer: Optional[Tokenizer] = None
        self.tokenizer_hash: str = "fallback_character_heuristic"
        self._load_tokenizer()

    def _load_tokenizer(self) -> None:
        tok_path = self.config.tokenizer_path
        if os.path.exists(tok_path):
            try:
                self.tokenizer = Tokenizer.load(tok_path)
                vocab_items = sorted((str(k), v) for k, v in getattr(self.tokenizer.vocab, "_token_to_id", {}).items())
                vocab_bytes = str(vocab_items).encode("utf-8")
                self.tokenizer_hash = hashlib.sha256(vocab_bytes).hexdigest()[:16]
                print(f"📊 [Manifest] Loaded Tokenizer from '{tok_path}' (Vocab: {len(self.tokenizer.vocab):,}, Hash: {self.tokenizer_hash})")
            except Exception as e:
                print(f"⚠️ [Manifest] Could not load Tokenizer from '{tok_path}': {e}. Using fallback character estimates.")
                self.tokenizer = None
        else:
            print(f"⚠️ [Manifest] Tokenizer path '{tok_path}' not found on disk. Using fallback.")

    def _count_tokens(self, sample: SFTSample) -> int:
        full_text = "\n\n".join(f"{m.role}: {m.content}" for m in sample.messages)
        if self.tokenizer:
            return len(self.tokenizer.encode(full_text, allowed_special=True))
        # Fallback heuristic: 1 token ~ 3.8 characters
        return max(1, int(len(full_text) / 3.8))

    def _compute_file_sha256(self, file_path: str) -> str:
        if not os.path.exists(file_path):
            return ""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def compute_distribution(self, samples: List[SFTSample]) -> Dict[str, Any]:
        if not samples:
            return {
                "total_samples": 0,
                "total_tokens": 0,
                "token_stats": {
                    "mean": 0.0, "median_p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "min": 0, "max": 0
                },
                "by_pillar": {},
                "by_source": {},
            }

        token_counts = [self._count_tokens(s) for s in samples]
        arr = np.array(token_counts)

        by_pillar: Dict[str, List[int]] = defaultdict(list)
        by_source: Dict[str, List[int]] = defaultdict(list)
        for s, tok_cnt in zip(samples, token_counts):
            by_pillar[s.pillar].append(tok_cnt)
            by_source[s.provenance.source_name].append(tok_cnt)

        pillar_stats = {}
        for p, tokens in by_pillar.items():
            pillar_stats[p] = {
                "samples": len(tokens),
                "total_tokens": int(sum(tokens)),
                "mean_tokens": float(np.mean(tokens)),
            }

        source_stats = {}
        for src, tokens in by_source.items():
            source_stats[src] = {
                "samples": len(tokens),
                "total_tokens": int(sum(tokens)),
                "mean_tokens": float(np.mean(tokens)),
            }

        return {
            "total_samples": len(samples),
            "total_tokens": int(arr.sum()),
            "token_stats": {
                "mean": float(arr.mean()),
                "median_p50": float(np.percentile(arr, 50)),
                "p90": float(np.percentile(arr, 90)),
                "p95": float(np.percentile(arr, 95)),
                "p99": float(np.percentile(arr, 99)),
                "min": int(arr.min()),
                "max": int(arr.max()),
            },
            "by_pillar": pillar_stats,
            "by_source": source_stats,
        }

    def generate_manifest(
        self,
        train_samples: List[SFTSample],
        val_samples: List[SFTSample],
        curation_stats: Dict[str, Any],
        dedup_stats: Dict[str, Any],
        sampling_stats: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build comprehensive JSON manifest dictionary."""
        train_dist = self.compute_distribution(train_samples)
        val_dist = self.compute_distribution(val_samples)

        train_path = os.path.join(self.config.output_dir, "train.jsonl")
        val_path = os.path.join(self.config.output_dir, "validation.jsonl")

        manifest = {
            "dataset_version": self.config.version,
            "pipeline_name": "SFT-Data-Platform",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "config_hash": self.config.config_hash,
            "seed": self.config.seed,
            "tokenizer": {
                "path": self.config.tokenizer_path,
                "identity_hash": self.tokenizer_hash,
                "is_real_tokenizer": self.tokenizer is not None,
            },
            "summary": {
                "target_examples": self.config.target_examples,
                "total_retained_samples": len(train_samples) + len(val_samples),
                "train_samples": len(train_samples),
                "validation_samples": len(val_samples),
                "total_tokens": train_dist["total_tokens"] + val_dist["total_tokens"],
                "avg_tokens_per_example": float(
                    (train_dist["total_tokens"] + val_dist["total_tokens"]) / max(1, len(train_samples) + len(val_samples))
                ),
            },
            "hashes": {
                "train_sha256": self._compute_file_sha256(train_path),
                "validation_sha256": self._compute_file_sha256(val_path),
            },
            "splits": {
                "train": train_dist,
                "validation": val_dist,
            },
            "pipeline_stages": {
                "curation": curation_stats,
                "deduplication": dedup_stats,
                "sampling": sampling_stats,
            },
            "pillars_configuration": {
                p_name: {
                    "weight": p_cfg.weight,
                    "target_count": sampling_stats.get("pillar_targets", {}).get(p_name, int(round(self.config.target_examples * p_cfg.weight))),
                    "actual_count": sampling_stats.get("pillar_actual", {}).get(p_name, train_dist["by_pillar"].get(p_name, {}).get("samples", 0)),
                    "sources": [s.name for s in p_cfg.sources],
                }
                for p_name, p_cfg in self.config.pillars.items()
            },
        }
        return manifest

    def save_manifest_and_card(
        self,
        output_dir: str,
        manifest: Dict[str, Any],
    ) -> str:
        """Write manifest.json and dataset card markdown."""
        os.makedirs(output_dir, exist_ok=True)
        manifest_path = os.path.join(output_dir, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        # Generate summary markdown card
        card_path = os.path.join(output_dir, "DATASET_CARD.md")
        summary = manifest["summary"]
        train_tok = manifest["splits"]["train"]["token_stats"]

        card_md = f"""# SFT Instruction Dataset Card (v{manifest['dataset_version']})

Generated on: `{manifest['timestamp_utc']}`  
Config Hash: `{manifest['config_hash']}` | PRNG Seed: `{manifest['seed']}`  
Tokenizer Hash: `{manifest['tokenizer']['identity_hash']}`

## 📊 Dataset Overview
* **Total Samples:** {summary['total_retained_samples']:,} (Train: {summary['train_samples']:,} | Val: {summary['validation_samples']:,})
* **Total Tokens:** {summary['total_tokens']:,} (Avg Tokens/Sample: `{summary['avg_tokens_per_example']:.1f}`)
* **Token Length (Train):** Mean: `{train_tok['mean']:.1f}` | Median (P50): `{train_tok['median_p50']:.0f}` | P95: `{train_tok['p95']:.0f}` | Max: `{train_tok['max']}`

## 🏛️ 4-Pillar Mixture Distribution
| Pillar | Target Weight | Target Samples | Retained Train Samples | Total Train Tokens |
|---|---|---|---|---|
"""
        for p, s in manifest["splits"]["train"]["by_pillar"].items():
            p_target = manifest["pillars_configuration"].get(p, {}).get("target_count", 0)
            p_weight = manifest["pillars_configuration"].get(p, {}).get("weight", 0.0)
            card_md += f"| **{p.title()}** | `{p_weight*100:.0f}%` | {p_target:,} | {s['samples']:,} | {s['total_tokens']:,} |\n"

        with open(card_path, "w", encoding="utf-8") as f:
            f.write(card_md)

        print(f"📜 [Manifest] Exported manifest to '{manifest_path}' and dataset card to '{card_path}'")
        return manifest_path
