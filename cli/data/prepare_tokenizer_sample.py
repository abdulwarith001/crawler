#!/usr/bin/env python3
"""
Production Multi-Domain Tokenizer Sample Preparer with Declarative YAML Configuration.
Tailored for Specialized Nylon-1.35B Assistant with structured tool calling, LaTeX reasoning,
polyglot code, and educational/dialogue corpora.

Features:
- Strict per-domain and per-language byte budgets (no source starvation).
- Domain-aware Unicode normalization (NFC for code/math/tools, NFKC for natural language prose).
- Preserves code indentation, backticks, and technical syntax verbatim.
- Structured tool-calling extraction (Glaive FC v2, xLAM-60k) with ChatML + tool delimiters.
- Synthetic JSON Schema, API signature, and identifier generator for dense subword coverage.
- Resilient network streaming with exponential backoff retries.
- Exact SHA-256 deduplication and reproducible shuffle.
- Emits output/tokenizer/corpus_manifest.json with documents, bytes, chars, and estimated token metrics.

Usage:
    PYTHONPATH=. python3 cli/data/prepare_tokenizer_sample.py --config config/yaml/prepare_tokenizer.yaml
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import yaml


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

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

        # Domain-aware Normalization configs
        norm_cfg = self.config.get("normalization", {})
        self.exact_dedup_enabled = norm_cfg.get("exact_dedup", True)

        self.normalizer_nfkc = DocumentNormalizer(
            normalize_unicode=True,
            unicode_form="NFKC",
            normalize_quotes=True,
            normalize_dashes=True,
        )
        self.normalizer_nfc = DocumentNormalizer(
            normalize_unicode=True,
            unicode_form="NFC",
            normalize_quotes=False,  # Preserve exact quotes and backticks in code/math/tools
            normalize_dashes=False,
        )

        # Quality filter
        quality_cfg = self.config.get("quality", {})
        self.min_doc_chars = quality_cfg.get("min_document_chars", 50)
        self.max_rep_ratio = quality_cfg.get("max_repetition_ratio", 0.20)
        self.quality_filter = TextQualityFilter(
            min_words=max(3, self.min_doc_chars // 15),
            max_repetition_ratio=self.max_rep_ratio,
        )

        self.seen_hashes: set[str] = set()

        # Quotas from YAML
        self.quotas = self.config.get("quotas", {
            "educational": 0.40,
            "general": 0.25,
            "math": 0.15,
            "code": 0.15,
            "tool_calling": 0.05,
        })
        quota_sum = sum(self.quotas.values())
        if abs(quota_sum - 1.0) > 1e-4:
            self.quotas = {k: v / quota_sum for k, v in self.quotas.items()}

        raw_code_langs = self.config.get("code_languages", {
            "python": 0.40,
            "typescript": 0.25,
            "javascript": 0.15,
            "sql": 0.10,
            "bash": 0.10,
        })
        lang_sum = sum(raw_code_langs.values())
        self.code_languages = {k: v / lang_sum for k, v in raw_code_langs.items()}

        self.domain_budgets = {
            domain: int(self.target_bytes * ratio)
            for domain, ratio in self.quotas.items()
        }

    def _get_normalizer(self, domain: str) -> DocumentNormalizer:
        """Select domain-aware normalizer (NFC for code/math/tools, NFKC for prose)."""
        if domain in ("code", "math", "tool_calling"):
            return self.normalizer_nfc
        return self.normalizer_nfkc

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
        split: Optional[str] = None,
        max_bytes: int = 10_000_000,
        text_column: str = "text",
        domain: str = "general",
        max_retries: int = 5,
    ) -> Tuple[List[str], int]:
        """Stream documents from HuggingFace dataset with retry, backoff, and auto-split detection."""
        docs = []
        collected_bytes = 0
        normalizer = self._get_normalizer(domain)

        try:
            from datasets import load_dataset
        except ImportError:
            print("    ⚠️ Error: 'datasets' package not found. Run pip install datasets.")
            return docs, collected_bytes

        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        target_split = split or "train"
        load_kwargs: Dict[str, Any] = {
            "split": target_split,
            "streaming": True,
            "token": hf_token,
            "trust_remote_code": False,
        }
        if subset:
            load_kwargs["name"] = subset
        if data_dir:
            load_kwargs["data_dir"] = data_dir

        for attempt in range(1, max_retries + 1):
            try:
                ds = load_dataset(dataset_name, **load_kwargs)
                for item in ds:
                    # Extract text or dialogue fields
                    text = ""
                    if text_column in item and item[text_column]:
                        text = item[text_column]
                    elif "content" in item and item["content"]:
                        text = item["content"]
                    elif "code" in item and item["code"]:
                        text = item["code"]
                    elif "messages" in item and isinstance(item["messages"], list):
                        # Convert messages to formatted dialogue
                        parts = []
                        for msg in item["messages"]:
                            role = msg.get("role", "user")
                            cnt = msg.get("content", "")
                            parts.append(f"<|im_start|>{role}\n{cnt}<|im_end|>")
                        text = "\n".join(parts)
                    elif "system" in item and "chat" in item and item["chat"]:
                        # Glaive Function Calling v2 Format
                        sys_txt = item.get("system") or ""
                        chat_txt = item.get("chat") or ""
                        # Convert Glaive tags to ChatML + tool tags
                        chat_formatted = chat_txt.replace("<functioncall>", "\n<|tool_call|>\n").replace("<FUNCTIONCALL>", "\n<|tool_call|>\n")
                        chat_formatted = chat_formatted.replace("</functioncall>", "\n<|/tool_call|>\n").replace("</FUNCTIONCALL>", "\n<|/tool_call|>\n")
                        chat_formatted = chat_formatted.replace("<functionresponse>", "\n<|tool_response|>\n").replace("<FUNCTIONRESPONSE>", "\n<|tool_response|>\n")
                        chat_formatted = chat_formatted.replace("</functionresponse>", "\n<|/tool_response|>\n").replace("</FUNCTIONRESPONSE>", "\n<|/tool_response|>\n")
                        chat_formatted = re.sub(r"(?:^|\n)USER:\s*", r"\n<|im_start|>user\n", chat_formatted)
                        chat_formatted = re.sub(r"(?:^|\n)ASSISTANT:\s*", r"<|im_end|>\n<|im_start|>assistant\n", chat_formatted)
                        chat_formatted = re.sub(r"(?:^|\n)FUNCTION RESPONSE:\s*", r"<|im_end|>\n<|im_start|>tool\n", chat_formatted)
                        if sys_txt:
                            text = f"<|im_start|>system\n{sys_txt}<|im_end|>\n{chat_formatted}<|im_end|>"
                        else:
                            text = f"{chat_formatted}<|im_end|>"
                    elif "tools" in item and "query" in item:
                        # xLAM Function Calling 60k Format
                        tools_str = item["tools"] if isinstance(item["tools"], str) else json.dumps(item["tools"], indent=2)
                        query_str = item.get("query", "")
                        ans_str = item.get("answers", "")
                        if isinstance(ans_str, (list, dict)):
                            ans_str = json.dumps(ans_str, indent=2)
                        text = (
                            f"<|im_start|>system\nYou are a helpful assistant with access to the following tools:\n{tools_str}<|im_end|>\n"
                            f"<|im_start|>user\n{query_str}<|im_end|>\n"
                            f"<|im_start|>assistant\n<|tool_call|>\n{ans_str}\n<|/tool_call|><|im_end|>"
                        )
                    elif "prompt" in item and "response" in item:
                        text = f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n{item['response']}<|im_end|>"

                    if not text or not isinstance(text, str):
                        continue

                    clean = normalizer.normalize(text)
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
                        break

                # Successfully completed or reached budget
                return docs, collected_bytes

            except Exception as e:
                err_msg = str(e)
                # Auto-recovery for non-standard split names (e.g. train_sft in ultrachat)
                if ("Bad split" in err_msg or "Unknown split" in err_msg or "Available splits" in err_msg):
                    for fallback_split in ("train_sft", "train_gen", "train", "default", "data"):
                        if fallback_split in err_msg and load_kwargs.get("split") != fallback_split:
                            print(f"    ℹ️ Auto-selected split '{fallback_split}' for {dataset_name}")
                            load_kwargs["split"] = fallback_split
                            break

                wait_s = 2 ** attempt
                print(f"    ⚠️ Warning on {dataset_name} (Attempt {attempt}/{max_retries}): {e}. Retrying in {wait_s}s...")
                time.sleep(wait_s)
                if collected_bytes >= max_bytes:
                    break

        return docs, collected_bytes


    def _stream_tool_datasets(self, budget_bytes: int) -> Tuple[List[str], int]:
        """Stream and extract structured tool calling records from 100% real datasets (Glaive FC v2 and xLAM)."""
        docs = []
        collected = 0

        tool_sources = self.config.get("remote_datasets", {}).get("tool_calling", {})
        glaive_ds = tool_sources.get("glaive", "glaiveai/glaive-function-calling-v2") if isinstance(tool_sources, dict) else "glaiveai/glaive-function-calling-v2"
        xlam_ds = tool_sources.get("xlam", "Salesforce/xlam-function-calling-60k") if isinstance(tool_sources, dict) else "Salesforce/xlam-function-calling-60k"

        print(f"    • Streaming from Glaive FC v2 ({glaive_ds})...")
        glaive_docs, glaive_b = self._stream_hf_dataset(
            dataset_name=glaive_ds,
            max_bytes=budget_bytes,
            domain="tool_calling",
        )
        docs.extend(glaive_docs)
        collected += glaive_b
        print(f"      ↳ Glaive: {glaive_b / (1024*1024):.2f} MB in {len(glaive_docs):,} records")

        # Stream from xLAM if needed to reach budget
        if collected < budget_bytes:
            rem_budget = budget_bytes - collected
            print(f"    • Streaming from xLAM-60k ({xlam_ds})...")
            xlam_docs, xlam_b = self._stream_hf_dataset(
                dataset_name=xlam_ds,
                max_bytes=rem_budget,
                domain="tool_calling",
            )
            docs.extend(xlam_docs)
            collected += xlam_b
            print(f"      ↳ xLAM: {xlam_b / (1024*1024):.2f} MB in {len(xlam_docs):,} records")

        return docs, collected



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

        # Helper to extract dataset name, subset, and split from string or dict
        def _parse_ds_cfg(cfg_entry: Any, default_name: str, default_subset: Optional[str] = None, default_split: Optional[str] = None) -> Tuple[str, Optional[str], Optional[str]]:
            if isinstance(cfg_entry, dict):
                return cfg_entry.get("dataset", default_name), cfg_entry.get("subset", default_subset), cfg_entry.get("split", default_split)
            elif isinstance(cfg_entry, str):
                return cfg_entry, default_subset, default_split
            return default_name, default_subset, default_split

        # -------------------------------------------------------------
        # 1. Polyglot Code Domain (15% Quota)
        # -------------------------------------------------------------
        code_budget = self.domain_budgets.get("code", 0)
        print(f"💻 Collecting CODE Domain (Budget: {code_budget / (1024*1024):.1f} MB)...")
        code_docs = []
        code_bytes = 0
        code_ds_name, _, code_split = _parse_ds_cfg(remote_datasets.get("code"), "bigcode/the-stack-dedup")

        STACK_V2_LANG_MAP = {
            "python": "Python",
            "typescript": "TypeScript",
            "javascript": "JavaScript",
            "rust": "Rust",
            "cpp": "C++",
            "go": "Go",
            "java": "Java",
            "sql": "SQL",
            "bash": "Shell",
            "shell": "Shell",
        }

        for lang, lang_ratio in self.code_languages.items():
            lang_budget = int(code_budget * lang_ratio)
            print(f"  • {lang.capitalize():<12} (Quota: {lang_budget / (1024*1024):.2f} MB)...")

            if "the-stack-dedup" in code_ds_name or "the-stack" in code_ds_name:
                folder_name = "shell" if lang.lower() in ("bash", "sh", "shell") else lang.lower()
                docs, b = self._stream_hf_dataset(
                    dataset_name=code_ds_name,
                    data_dir=f"data/{folder_name}",
                    split=code_split,
                    max_bytes=lang_budget,
                    domain="code",
                )
            else:
                hf_lang_config = STACK_V2_LANG_MAP.get(lang.lower(), lang.capitalize())
                docs, b = self._stream_hf_dataset(
                    dataset_name=code_ds_name,
                    subset=hf_lang_config,
                    split=code_split,
                    max_bytes=lang_budget,
                    domain="code",
                )
            code_docs.extend(docs)
            code_bytes += b

        code_chars = sum(len(d) for d in code_docs)
        accounting_report["code"] = {
            "bytes": code_bytes,
            "documents": len(code_docs),
            "characters": code_chars,
            "estimated_tokens": int(code_chars / 3.6),
        }
        all_collected_docs.extend(code_docs)
        print(f"  ✓ Code Collected: {code_bytes / (1024*1024):.2f} MB in {len(code_docs):,} documents\n")

        # -------------------------------------------------------------
        # 2. Math & Reasoning Domain (15% Quota)
        # -------------------------------------------------------------
        math_budget = self.domain_budgets.get("math", 0)
        math_ds_name, math_sub, math_split = _parse_ds_cfg(remote_datasets.get("math"), "open-web-math/open-web-math")
        print(f"📐 Collecting MATH Domain (Budget: {math_budget / (1024*1024):.1f} MB)...")
        math_docs, math_bytes = self._stream_hf_dataset(
            dataset_name=math_ds_name,
            subset=math_sub,
            split=math_split,
            max_bytes=math_budget,
            domain="math",
        )
        math_chars = sum(len(d) for d in math_docs)
        accounting_report["math"] = {
            "bytes": math_bytes,
            "documents": len(math_docs),
            "characters": math_chars,
            "estimated_tokens": int(math_chars / 3.7),
        }
        all_collected_docs.extend(math_docs)
        print(f"  ✓ Math Collected: {math_bytes / (1024*1024):.2f} MB in {len(math_docs):,} documents\n")

        # -------------------------------------------------------------
        # 3. High-Quality Educational Prose (40% Quota)
        # -------------------------------------------------------------
        edu_budget = self.domain_budgets.get("educational", 0)
        edu_ds_name, edu_sub, edu_split = _parse_ds_cfg(remote_datasets.get("educational"), "HuggingFaceFW/fineweb-edu", "sample-10BT")
        print(f"📚 Collecting EDUCATIONAL Domain (Budget: {edu_budget / (1024*1024):.1f} MB)...")
        edu_docs, edu_bytes = self._stream_hf_dataset(
            dataset_name=edu_ds_name,
            subset=edu_sub,
            split=edu_split,
            max_bytes=edu_budget,
            domain="educational",
        )
        edu_chars = sum(len(d) for d in edu_docs)
        accounting_report["educational"] = {
            "bytes": edu_bytes,
            "documents": len(edu_docs),
            "characters": edu_chars,
            "estimated_tokens": int(edu_chars / 4.0),
        }
        all_collected_docs.extend(edu_docs)
        print(f"  ✓ Educational Collected: {edu_bytes / (1024*1024):.2f} MB in {len(edu_docs):,} documents\n")

        # -------------------------------------------------------------
        # 4. Multi-Turn Dialogue & Instructions (25% Quota)
        # -------------------------------------------------------------
        gen_budget = self.domain_budgets.get("general", 0)
        gen_ds_name, gen_sub, gen_split = _parse_ds_cfg(remote_datasets.get("general"), "HuggingFaceH4/ultrachat_200k", default_split="train_sft")
        print(f"💬 Collecting DIALOGUE/GENERAL Domain (Budget: {gen_budget / (1024*1024):.1f} MB)...")
        gen_docs, gen_bytes = self._stream_hf_dataset(
            dataset_name=gen_ds_name,
            subset=gen_sub,
            split=gen_split,
            max_bytes=gen_budget,
            domain="general",
        )

        gen_chars = sum(len(d) for d in gen_docs)
        accounting_report["general"] = {
            "bytes": gen_bytes,
            "documents": len(gen_docs),
            "characters": gen_chars,
            "estimated_tokens": int(gen_chars / 3.9),
        }
        all_collected_docs.extend(gen_docs)
        print(f"  ✓ Dialogue/General Collected: {gen_bytes / (1024*1024):.2f} MB in {len(gen_docs):,} documents\n")

        # -------------------------------------------------------------
        # 5. Tool & Function Calling Domain (5% Quota)
        # -------------------------------------------------------------
        tool_budget = self.domain_budgets.get("tool_calling", 0)
        print(f"🛠️  Collecting TOOL CALLING & JSON SCHEMA Domain (Budget: {tool_budget / (1024*1024):.1f} MB)...")
        tool_docs, tool_bytes = self._stream_tool_datasets(budget_bytes=tool_budget)
        tool_chars = sum(len(d) for d in tool_docs)
        accounting_report["tool_calling"] = {
            "bytes": tool_bytes,
            "documents": len(tool_docs),
            "characters": tool_chars,
            "estimated_tokens": int(tool_chars / 3.4),
        }
        all_collected_docs.extend(tool_docs)
        print(f"  ✓ Tool Calling Collected: {tool_bytes / (1024*1024):.2f} MB in {len(tool_docs):,} documents\n")

        # -------------------------------------------------------------
        # 6. Deterministic Shuffle & Save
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
        total_chars = sum(len(d) for d in all_collected_docs)
        total_est_tokens = sum(v["estimated_tokens"] for v in accounting_report.values())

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
                "total_characters": total_chars,
                "estimated_total_tokens": total_est_tokens,
                "random_seed": self.seed,
                "domain_breakdown": accounting_report,
            }

            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest_data, f, indent=2)

        print("=" * 80)
        print("🎉 SAMPLING COMPLETE!")
        print(f"  • Corpus Path        : {out_path} ({final_bytes / (1024*1024):.2f} MB)")
        if stats_cfg.get("enabled", True):
            print(f"  • Manifest Path      : {manifest_path}")
        print(f"  • Total Documents    : {len(all_collected_docs):,}")
        print(f"  • Estimated Tokens   : ~{total_est_tokens:,}")
        print("=" * 80)
        return manifest_data


def main():
    parser = argparse.ArgumentParser(description="Production Tokenizer Corpus Sampler with YAML Config")
    parser.add_argument("--config", type=str, default="config/yaml/tokenizer/prepare.yaml", help="Path to YAML config")
    parser.add_argument("--output", type=str, default=None, help="Override output corpus file path")
    parser.add_argument("--target-mb", type=int, default=None, help="Override target size in MB")

    args = parser.parse_args()

    config_path = args.config
    if not os.path.exists(config_path) and os.path.exists("config/yaml/prepare_tokenizer.yaml"):
        config_path = "config/yaml/prepare_tokenizer.yaml"

    config_dict = {}
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f) or {}

    sampler = TokenizerCorpusSampler(config_dict=config_dict, cli_target_mb=args.target_mb)
    sampler.collect_corpus(output_path=args.output)


if __name__ == "__main__":
    main()
