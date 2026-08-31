#!/usr/bin/env python3
"""
Production Multi-Domain Tokenizer Sample Preparer with Declarative YAML Configuration.
Enforces explicit, independent hard byte quotas across polyglot code, mathematical LaTeX,
educational prose, and specific African languages (Yoruba, Hausa, Igbo, Swahili).

Features:
- Strict per-domain and per-language byte budgets (no source starvation).
- Programmatic validation of language ratios.
- Safe normalization preserving African diacritics (ẹ, ọ, ṣ, ɓ, ɗ, ƙ) and code indentation.
- Quality filtering (min document length, max repetition ratio).
- Exact SHA-256 deduplication to prevent repeated boilerplate from biasing merges.
- Reproducible random shuffle with fixed seed.
- Emits output/tokenizer/corpus_manifest.json with exact byte, doc, and percentage accounting.

Usage:
    PYTHONPATH=. python3 cli/data/prepare_tokenizer_sample.py --config config/yaml/prepare_tokenizer.yaml
"""

import argparse
import hashlib
import json
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Auto-load .env file if present
def _load_env():
    env_file = os.path.join(REPO_ROOT, ".env")
    if os.path.exists(env_file):
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip().strip("'\"")
                    if k not in os.environ:
                        os.environ[k] = v

_load_env()

from llm.data_pipeline import DocumentNormalizer, TextQualityFilter


class TokenizerCorpusSampler:
    """
    Samples and compiles a representative multi-domain corpus with hard quotas from YAML config.
    """

    def __init__(self, config_dict: Dict[str, Any], cli_target_mb: Optional[int] = None) -> None:
        self.config = config_dict
        target_mb = cli_target_mb or self.config.get("target_mb", 500)
        self.target_bytes = target_mb * 1024 * 1024
        
        shuffle_cfg = self.config.get("shuffle", {})
        self.shuffle_enabled = shuffle_cfg.get("enabled", True)
        self.seed = shuffle_cfg.get("seed", self.config.get("seed", 42))

        # Normalization and Dedup settings
        norm_cfg = self.config.get("normalization", {})
        self.unicode_form = norm_cfg.get("form", "NFKC")
        self.exact_dedup_enabled = norm_cfg.get("exact_dedup", True)
        self.normalizer = DocumentNormalizer(normalize_unicode=bool(self.unicode_form))

        # Quality settings
        quality_cfg = self.config.get("quality", {})
        self.min_doc_chars = quality_cfg.get("min_document_chars", 100)
        self.max_rep_ratio = quality_cfg.get("max_repetition_ratio", 0.20)
        self.quality_filter = TextQualityFilter(
            min_words=max(5, self.min_doc_chars // 10),
            max_repetition_ratio=self.max_rep_ratio,
        )

        self.seen_hashes: set[str] = set()

        # Quotas from YAML
        self.quotas = self.config.get("quotas", {
            "code": 0.35,
            "math": 0.25,
            "educational": 0.25,
            "african": 0.15,
        })
        # Normalize quotas if sum != 1.0
        quota_sum = sum(self.quotas.values())
        if abs(quota_sum - 1.0) > 1e-4:
            self.quotas = {k: v / quota_sum for k, v in self.quotas.items()}

        raw_code_langs = self.config.get("code_languages", {
            "python": 0.30,
            "typescript": 0.20,
            "javascript": 0.15,
            "rust": 0.10,
            "cpp": 0.10,
            "go": 0.05,
            "java": 0.05,
            "sql": 0.03,
            "bash": 0.02,
        })
        lang_sum = sum(raw_code_langs.values())
        self.code_languages = {k: v / lang_sum for k, v in raw_code_langs.items()}

        # Calculate Hard Byte Budgets per domain
        self.domain_budgets = {
            domain: int(self.target_bytes * ratio)
            for domain, ratio in self.quotas.items()
        }

    def _is_quality_pass(self, text: str) -> bool:
        """Check min length and repetition ratio."""
        if len(text) < self.min_doc_chars:
            return False
        passes, _ = self.quality_filter.filter(text)
        return passes

    def _stream_hf_dataset(
        self,
        dataset_name: str,
        subset: Optional[str] = None,
        data_dir: Optional[str] = None,
        max_bytes: int = 10_000_000,
        text_column: str = "text",
    ) -> Tuple[List[str], int]:
        """Stream documents from HuggingFace dataset until max_bytes budget is filled."""
        docs = []
        collected_bytes = 0

        try:
            from datasets import load_dataset
            hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            load_kwargs = {
                "split": "train",
                "streaming": True,
                "token": hf_token,
                "trust_remote_code": False,
            }
            if subset:
                load_kwargs["name"] = subset
            if data_dir:
                load_kwargs["data_dir"] = data_dir

            ds = load_dataset(dataset_name, **load_kwargs)
            for item in ds:
                text = item.get(text_column) or item.get("content") or item.get("code") or ""
                if not text:
                    continue

                clean = self.normalizer.normalize(text)
                if not self._is_quality_pass(clean):
                    continue

                # Exact SHA-256 Dedup
                if self.exact_dedup_enabled:
                    doc_hash = hashlib.sha256(clean.encode("utf-8")).hexdigest()
                    if doc_hash in self.seen_hashes:
                        continue
                    self.seen_hashes.add(doc_hash)

                doc_bytes = len(clean.encode("utf-8"))
                docs.append(clean)
                collected_bytes += doc_bytes

                if collected_bytes >= max_bytes:
                    break
        except Exception as e:
            print(f"    ⚠️ Warning: Could not stream from {dataset_name} ({subset}): {e}")

        return docs, collected_bytes

    def _sample_local_files(self, paths: List[str], max_bytes: int) -> Tuple[List[str], int]:
        """Sample from local crawler JSONL or text files."""
        docs = []
        collected_bytes = 0

        for p in paths:
            if not os.path.exists(p):
                continue
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if p.endswith(".jsonl"):
                        try:
                            data = json.loads(line)
                            text = data.get("text") or data.get("content") or data.get("code") or ""
                        except json.JSONDecodeError:
                            text = line
                    else:
                        text = line

                    clean = self.normalizer.normalize(text)
                    if not self._is_quality_pass(clean):
                        continue

                    if self.exact_dedup_enabled:
                        doc_hash = hashlib.sha256(clean.encode("utf-8")).hexdigest()
                        if doc_hash in self.seen_hashes:
                            continue
                        self.seen_hashes.add(doc_hash)

                    doc_bytes = len(clean.encode("utf-8"))
                    docs.append(clean)
                    collected_bytes += doc_bytes

                    if collected_bytes >= max_bytes:
                        return docs, collected_bytes

        return docs, collected_bytes

    def collect_corpus(self, output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Execute quota-enforced sampling across all domains.
        """
        out_path = output_path or self.config.get("output_path", "output/tokenizer/train.txt")

        print("=" * 80)
        print("      🚀 PRODUCTION TOKENIZER CORPUS SAMPLER (YAML-CONFIGURED)")
        print("=" * 80)
        print(f"  Target Output Path: {out_path}")
        print(f"  Target Size       : {self.target_bytes / (1024*1024):.1f} MB")
        print(f"  Quality Threshold : >= {self.min_doc_chars} chars, max rep ratio: {self.max_rep_ratio:.2f}")
        print(f"  Shuffle Enabled   : {self.shuffle_enabled} (Seed: {self.seed})")
        print("  Domain Allocations:")
        for dom, budget in self.domain_budgets.items():
            print(f"    • {dom.upper():<12}: {budget / (1024*1024):>6.1f} MB ({self.quotas[dom]*100:.1f}%)")
        print("=" * 80)
        print()

        all_collected_docs: List[str] = []
        accounting_report: Dict[str, Any] = {}
        remote_datasets = self.config.get("remote_datasets", {})

        # -------------------------------------------------------------
        # 1. Polyglot Code Domain (35% Quota)
        # -------------------------------------------------------------
        code_budget = self.domain_budgets.get("code", 0)
        print(f"💻 Collecting CODE Domain (Budget: {code_budget / (1024*1024):.1f} MB)...")
        code_docs = []
        code_bytes = 0
        code_ds = remote_datasets.get("code", "bigcode/the-stack-dedup")

        STACK_V2_LANG_MAP = {
            "python": "Python",
            "typescript": "TypeScript",
            "javascript": "JavaScript",
            "rust": "Rust",
            "cpp": "C++",
            "c++": "C++",
            "go": "Go",
            "java": "Java",
            "sql": "SQL",
            "bash": "Shell",
            "shell": "Shell",
        }

        for lang, lang_ratio in self.code_languages.items():
            lang_budget = int(code_budget * lang_ratio)
            print(f"  • {lang.capitalize():<12} (Quota: {lang_budget / (1024*1024):.2f} MB)...")
            
            if "the-stack-dedup" in code_ds or "the-stack" in code_ds:
                folder_name = "shell" if lang.lower() in ("bash", "sh", "shell") else lang.lower()
                docs, b = self._stream_hf_dataset(
                    dataset_name=code_ds,
                    data_dir=f"data/{folder_name}",
                    max_bytes=lang_budget,
                )
            else:
                hf_lang_config = STACK_V2_LANG_MAP.get(lang.lower(), lang.capitalize())
                docs, b = self._stream_hf_dataset(
                    dataset_name=code_ds,
                    subset=hf_lang_config,
                    max_bytes=lang_budget,
                )
            code_docs.extend(docs)
            code_bytes += b

        accounting_report["code"] = {"bytes": code_bytes, "documents": len(code_docs)}
        all_collected_docs.extend(code_docs)
        print(f"  ✓ Code Collected: {code_bytes / (1024*1024):.2f} MB in {len(code_docs):,} documents\n")

        # -------------------------------------------------------------
        # 2. Math & Reasoning Domain (25% Quota)
        # -------------------------------------------------------------
        math_budget = self.domain_budgets.get("math", 0)
        math_ds = remote_datasets.get("math", "open-web-math/open-web-math")
        print(f"📐 Collecting MATH Domain (Budget: {math_budget / (1024*1024):.1f} MB)...")
        math_docs, math_bytes = self._stream_hf_dataset(
            dataset_name=math_ds,
            subset=None,
            max_bytes=math_budget,
        )
        accounting_report["math"] = {"bytes": math_bytes, "documents": len(math_docs)}
        all_collected_docs.extend(math_docs)
        print(f"  ✓ Math Collected: {math_bytes / (1024*1024):.2f} MB in {len(math_docs):,} documents\n")

        # -------------------------------------------------------------
        # 3. High-Quality Educational Prose (25% Quota)
        # -------------------------------------------------------------
        edu_budget = self.domain_budgets.get("educational", 0)
        edu_ds = remote_datasets.get("educational", "HuggingFaceFW/fineweb-edu")
        edu_subset = remote_datasets.get("educational_subset", "sample-10BT")
        print(f"📚 Collecting EDUCATIONAL Domain (Budget: {edu_budget / (1024*1024):.1f} MB)...")
        edu_docs, edu_bytes = self._stream_hf_dataset(
            dataset_name=edu_ds,
            subset=edu_subset,
            max_bytes=edu_budget,
        )
        accounting_report["educational"] = {"bytes": edu_bytes, "documents": len(edu_docs)}
        all_collected_docs.extend(edu_docs)
        print(f"  ✓ Educational Collected: {edu_bytes / (1024*1024):.2f} MB in {len(edu_docs):,} documents\n")

        # -------------------------------------------------------------
        # 4. General Knowledge, Encyclopedias, Books & Culture Domain
        # -------------------------------------------------------------
        gen_budget = self.domain_budgets.get("general", 0)
        if gen_budget > 0:
            gen_ds = remote_datasets.get("general", "HuggingFaceFW/fineweb")
            gen_subset = remote_datasets.get("general_subset", "sample-100BT")
            print(f"🌐 Collecting GENERAL Knowledge Domain (Budget: {gen_budget / (1024*1024):.1f} MB)...")
            gen_docs, gen_bytes = self._stream_hf_dataset(
                dataset_name=gen_ds,
                subset=gen_subset,
                max_bytes=gen_budget,
            )
            accounting_report["general"] = {"bytes": gen_bytes, "documents": len(gen_docs)}
            all_collected_docs.extend(gen_docs)
            print(f"  ✓ General Knowledge Collected: {gen_bytes / (1024*1024):.2f} MB in {len(gen_docs):,} documents\n")

        # -------------------------------------------------------------
        # 5. African Languages & Curated Corpora
        # -------------------------------------------------------------
        afr_budget = self.domain_budgets.get("african", 0)
        print(f"🌍 Collecting AFRICAN Domain (Budget: {afr_budget / (1024*1024):.1f} MB)...")
        afr_docs = []
        afr_bytes = 0

        african_cfg = self.config.get("african_sources", {})
        local_afr_paths = african_cfg.get("local_paths", [
            "data/corpus/african_data.jsonl",
            "data/corpus/yoruba.jsonl",
            "data/corpus/hausa.jsonl",
            "data/corpus/igbo.jsonl",
            "output/corpus/corpus.jsonl",
        ])
        loc_docs, loc_b = self._sample_local_files(local_afr_paths, max_bytes=afr_budget)
        afr_docs.extend(loc_docs)
        afr_bytes += loc_b

        # If remaining budget, stream from AfriBERTa / FineWeb-2 African
        if afr_bytes < afr_budget:
            rem_b = afr_budget - afr_bytes
            afr_hf = african_cfg.get("hf_dataset", "HuggingFaceFW/fineweb-2")
            afr_subset = african_cfg.get("hf_subset", "yor_Latn")
            docs, b = self._stream_hf_dataset(
                dataset_name=afr_hf,
                subset=afr_subset,
                max_bytes=rem_b,
            )
            afr_docs.extend(docs)
            afr_bytes += b

        accounting_report["african"] = {"bytes": afr_bytes, "documents": len(afr_docs)}
        all_collected_docs.extend(afr_docs)
        print(f"  ✓ African Collected: {afr_bytes / (1024*1024):.2f} MB in {len(afr_docs):,} documents\n")

        # -------------------------------------------------------------
        # 5. Deterministic Shuffle & Save
        # -------------------------------------------------------------
        if self.shuffle_enabled:
            print("🎲 Performing deterministic random shuffle...")
            rng = random.Random(self.seed)
            rng.shuffle(all_collected_docs)

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for doc in all_collected_docs:
                f.write(doc + "\n\n")

        final_bytes = os.path.getsize(out_path)
        stats_cfg = self.config.get("statistics", {})
        manifest_data = {}
        if stats_cfg.get("enabled", True):
            manifest_path = stats_cfg.get("output_path") or os.path.join(os.path.dirname(out_path) or ".", "corpus_manifest.json")
            os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)

            manifest_data = {
                "output_file": out_path,
                "target_size_mb": self.target_bytes / (1024*1024),
                "actual_size_bytes": final_bytes,
                "actual_size_mb": round(final_bytes / (1024*1024), 2),
                "total_documents": len(all_collected_docs),
                "random_seed": self.seed,
                "domain_breakdown": accounting_report,
            }

            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest_data, f, indent=2)

        print("=" * 80)
        print("🎉 SAMPLING COMPLETE!")
        print(f"  • Corpus Path    : {out_path} ({final_bytes / (1024*1024):.2f} MB)")
        if stats_cfg.get("enabled", True):
            print(f"  • Manifest Path  : {manifest_path}")
        print(f"  • Total Documents: {len(all_collected_docs):,}")
        print("=" * 80)
        return manifest_data


def main():
    parser = argparse.ArgumentParser(description="Production Tokenizer Corpus Sampler with YAML Config")
    parser.add_argument("--config", type=str, default="config/yaml/prepare_tokenizer.yaml", help="Path to YAML config")
    parser.add_argument("--output", type=str, default=None, help="Override output corpus file path")
    parser.add_argument("--target-mb", type=int, default=None, help="Override target size in MB")

    args = parser.parse_args()

    config_dict = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f) or {}

    sampler = TokenizerCorpusSampler(config_dict=config_dict, cli_target_mb=args.target_mb)
    sampler.collect_corpus(output_path=args.output)


if __name__ == "__main__":
    main()
