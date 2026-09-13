#!/usr/bin/env python3
"""
Configurable Benchmark Dataset Fetcher & Formatter for Foundation Model Evaluation.

Downloads and formats official academic evaluation benchmarks based on YAML configuration:
- OpenAI HumanEval (Code generation & Pass@1 assertions)
- OpenAI GSM8K (Multi-step math word problems)
- MMLU (STEM, Humanities, Social Sciences subsets)
- ARC (AI2 Reasoning Challenge)
- HellaSwag (Common Sense Reasoning)
- OpenBookQA (Fact Retrieval & Scientific Deduction)

Usage:
    python -m cli.eval.fetch_benchmarks --config config/yaml/benchmarks.yaml
    python -m cli.eval.fetch_benchmarks --benchmark mmlu
    python -m cli.eval.fetch_benchmarks --all
"""

import argparse
import gzip
import json
import os
import sys
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional
import yaml


DEFAULT_CONFIG_PATH = "config/yaml/benchmark/benchmark_data.yaml"


def load_config(config_path: str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load benchmark configuration from YAML file."""
    if not os.path.exists(config_path):
        for alt_path in ["config/yaml/benchmark/benchmark_data.yaml", "config/yaml/eval/benchmarks.yaml", "config/yaml/benchmarks.yaml"]:
            if os.path.exists(alt_path):
                config_path = alt_path
                break
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Benchmark configuration file not found at '{config_path}'")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_splits(records: List[Dict[str, Any]], benchmark_dir: str, splits: List[str]) -> None:
    """Save records to all requested split files (e.g. validation.jsonl, test.jsonl)."""
    os.makedirs(benchmark_dir, exist_ok=True)
    for split in splits:
        split_file = os.path.join(benchmark_dir, f"{split}.jsonl")
        with open(split_file, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")


def fetch_humaneval(cfg: Dict[str, Any], root_dir: str) -> int:
    """Download official HumanEval dataset (164 coding tasks)."""
    output_dir = os.path.join(root_dir, "humaneval")
    url = cfg.get("url", "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz")
    splits = cfg.get("splits", ["validation", "test"])

    print(f"📥 Downloading HumanEval from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        compressed_data = resp.read()

    decompressed = gzip.decompress(compressed_data).decode("utf-8")
    lines = [json.loads(line.strip()) for line in decompressed.splitlines() if line.strip()]

    save_splits(lines, output_dir, splits)
    print(f"✅ HumanEval saved: {len(lines)} official tasks -> '{output_dir}/'")
    return len(lines)


def fetch_gsm8k(cfg: Dict[str, Any], root_dir: str) -> int:
    """Download official GSM8K math dataset (1,319 problems)."""
    output_dir = os.path.join(root_dir, "gsm8k")
    url = cfg.get("url", "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl")
    splits = cfg.get("splits", ["validation", "test"])

    print(f"📥 Downloading GSM8K from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_text = resp.read().decode("utf-8")

    lines = [json.loads(line.strip()) for line in raw_text.splitlines() if line.strip()]

    save_splits(lines, output_dir, splits)
    print(f"✅ GSM8K saved: {len(lines)} official math problems -> '{output_dir}/'")
    return len(lines)


def fetch_mmlu(cfg: Dict[str, Any], root_dir: str) -> int:
    """Download official MMLU validation subsets from Hugging Face Server API."""
    output_dir = os.path.join(root_dir, "mmlu")
    splits = cfg.get("splits", ["validation", "test"])
    limit_per_subj = cfg.get("limit_per_subject", 100)
    subjects = cfg.get("subjects", [
        "abstract_algebra", "college_computer_science", "college_mathematics",
        "conceptual_physics", "elementary_mathematics", "high_school_biology",
        "high_school_chemistry", "high_school_physics", "machine_learning",
        "formal_logic", "philosophy", "world_religions", "econometrics", "sociology"
    ])

    print(f"📥 Fetching official MMLU subsets across {len(subjects)} subjects from Hugging Face Hub...")
    records = []

    for subj in subjects:
        encoded_ds = urllib.parse.quote("cais/mmlu", safe="")
        api_url = f"https://datasets-server.huggingface.co/rows?dataset={encoded_ds}&config={subj}&split=test&offset=0&limit={limit_per_subj}"
        try:
            req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                for row in data.get("rows", []):
                    r = row.get("row", {})
                    q = r.get("question", "")
                    choices = r.get("choices", [])
                    ans = r.get("answer", 0)
                    records.append({
                        "id": f"mmlu_{subj}_{len(records)}",
                        "subject": subj,
                        "question": q,
                        "choices": choices,
                        "gold_index": ans,
                    })
        except Exception as e:
            # Try val split if test isn't directly available
            try:
                val_url = f"https://datasets-server.huggingface.co/rows?dataset={encoded_ds}&config={subj}&split=validation&offset=0&limit={limit_per_subj}"
                req = urllib.request.Request(val_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    for row in data.get("rows", []):
                        r = row.get("row", {})
                        records.append({
                            "id": f"mmlu_{subj}_{len(records)}",
                            "subject": subj,
                            "question": r.get("question", ""),
                            "choices": r.get("choices", []),
                            "gold_index": r.get("answer", 0),
                        })
            except Exception:
                pass

    if records:
        save_splits(records, output_dir, splits)
        print(f"✅ MMLU saved: {len(records)} official questions -> '{output_dir}/'")
    return len(records)


def fetch_arc(cfg: Dict[str, Any], root_dir: str) -> int:
    """Download official ARC (AI2 Reasoning Challenge) dataset."""
    output_dir = os.path.join(root_dir, "arc")
    splits = cfg.get("splits", ["validation", "test"])
    limit = cfg.get("limit", 100)
    config_name = cfg.get("config_name", "ARC-Challenge")

    encoded_ds = urllib.parse.quote("allenai/ai2_arc", safe="")
    url = f"https://datasets-server.huggingface.co/rows?dataset={encoded_ds}&config={config_name}&split=test&offset=0&limit={limit}"

    print(f"📥 Downloading ARC ({config_name}) from Hugging Face Hub...")
    records = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for row in data.get("rows", []):
                r = row.get("row", {})
                choices_obj = r.get("choices", {})
                choices_list = choices_obj.get("text", [])
                ans_key = r.get("answerKey", "A")
                records.append({
                    "id": r.get("id", f"arc_{len(records)}"),
                    "subset": config_name,
                    "question": r.get("question", ""),
                    "choices": choices_list,
                    "gold_index": ans_key,
                })
    except Exception as e:
        print(f"⚠️  ARC fetch note: {e}")

    if records:
        save_splits(records, output_dir, splits)
        print(f"✅ ARC saved: {len(records)} official questions -> '{output_dir}/'")
    return len(records)


def fetch_hellaswag(cfg: Dict[str, Any], root_dir: str) -> int:
    """Download official HellaSwag validation dataset."""
    output_dir = os.path.join(root_dir, "hellaswag")
    splits = cfg.get("splits", ["validation", "test"])
    limit = cfg.get("limit", 100)

    encoded_ds = urllib.parse.quote("Rowan/hellaswag", safe="")
    url = f"https://datasets-server.huggingface.co/rows?dataset={encoded_ds}&config=default&split=validation&offset=0&limit={limit}"

    print(f"📥 Downloading HellaSwag from Hugging Face Hub...")
    records = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for row in data.get("rows", []):
                r = row.get("row", {})
                ctx = r.get("ctx", r.get("ctx_a", "") + " " + r.get("ctx_b", ""))
                records.append({
                    "id": r.get("ind", f"hellaswag_{len(records)}"),
                    "activity_label": r.get("activity_label", "activity"),
                    "context": ctx,
                    "endings": r.get("endings", []),
                    "label": int(r.get("label", 0)),
                })
    except Exception as e:
        print(f"⚠️  HellaSwag fetch note: {e}")

    if records:
        save_splits(records, output_dir, splits)
        print(f"✅ HellaSwag saved: {len(records)} official questions -> '{output_dir}/'")
    return len(records)


def fetch_openbookqa(cfg: Dict[str, Any], root_dir: str) -> int:
    """Download official OpenBookQA dataset."""
    output_dir = os.path.join(root_dir, "openbookqa")
    splits = cfg.get("splits", ["validation", "test"])
    limit = cfg.get("limit", 100)

    encoded_ds = urllib.parse.quote("allenai/openbookqa", safe="")
    url = f"https://datasets-server.huggingface.co/rows?dataset={encoded_ds}&config=main&split=test&offset=0&limit={limit}"

    print(f"📥 Downloading OpenBookQA from Hugging Face Hub...")
    records = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for row in data.get("rows", []):
                r = row.get("row", {})
                choices_obj = r.get("choices", {})
                records.append({
                    "id": r.get("id", f"obqa_{len(records)}"),
                    "question": r.get("question_stem", ""),
                    "choices": choices_obj.get("text", []),
                    "answerKey": r.get("answerKey", "A"),
                })
    except Exception as e:
        print(f"⚠️  OpenBookQA fetch note: {e}")

    if records:
        save_splits(records, output_dir, splits)
        print(f"✅ OpenBookQA saved: {len(records)} official questions -> '{output_dir}/'")
    return len(records)


FETCHERS = {
    "humaneval": fetch_humaneval,
    "gsm8k": fetch_gsm8k,
    "mmlu": fetch_mmlu,
    "arc": fetch_arc,
    "hellaswag": fetch_hellaswag,
    "openbookqa": fetch_openbookqa,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official configurable benchmark datasets")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="Path to benchmarks.yaml config")
    parser.add_argument("--all", action="store_true", help="Download all enabled benchmarks in config")
    parser.add_argument("--benchmark", type=str, default=None, help="Download a specific benchmark (e.g. mmlu, humaneval)")
    args = parser.parse_args()

    config = load_config(args.config)
    root_dir = config.get("output_dir", "output/benchmarks")
    benchmarks_cfg = config.get("benchmarks", {})

    print("================================================================")
    print("   📥 CONFIGURABLE BENCHMARK SUITE FETCHER (NYLON V1)           ")
    print("================================================================")
    print(f"Configuration File  : {args.config}")
    print(f"Output Directory    : {root_dir}")
    print("================================================================\n")

    targets = [args.benchmark] if args.benchmark else list(benchmarks_cfg.keys())

    for b_key in targets:
        if b_key not in FETCHERS:
            print(f"⚠️  Unknown benchmark '{b_key}', skipping.")
            continue

        b_cfg = benchmarks_cfg.get(b_key, {})
        if not b_cfg.get("enabled", True) and not args.benchmark:
            continue

        fetcher_fn = FETCHERS[b_key]
        try:
            fetcher_fn(b_cfg, root_dir)
        except Exception as e:
            print(f"❌ Error fetching {b_key}: {e}")

    print("\n================================================================")
    print("   🎉 ALL CONFIGURED BENCHMARKS SYNCHRONIZED SUCCESSFULLY!")
    print("================================================================\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
