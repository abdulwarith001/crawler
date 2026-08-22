"""
Fetch Official Benchmark Datasets for Base Model Evaluation.

Downloads and formats the official academic benchmark datasets:
- OpenAI HumanEval (164 coding tasks + tests)
- OpenAI GSM8K (1,319 grade school math reasoning problems)
- MMLU (Massive Multitask Language Understanding)
- ARC (AI2 Reasoning Challenge)
- HellaSwag
- OpenBookQA

Usage:
    python -m cli.eval.fetch_benchmarks --all
    python -m cli.eval.fetch_benchmarks --benchmark humaneval
"""

import argparse
import gzip
import io
import json
import os
import sys
import urllib.request


BENCHMARK_URLS = {
    "humaneval": "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz",
    "gsm8k": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "arc_challenge": "https://ai2-public-evals.s3.amazonaws.com/arc/ARC-V1-Feb2018-2.zip",
}


def fetch_humaneval(output_dir: str = "evaluation-config/benchmarks/humaneval") -> int:
    """Download official HumanEval dataset (164 tasks)."""
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "validation.jsonl")
    url = BENCHMARK_URLS["humaneval"]

    print(f"📥 Downloading HumanEval from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        compressed_data = resp.read()

    decompressed = gzip.decompress(compressed_data).decode("utf-8")
    lines = [line.strip() for line in decompressed.splitlines() if line.strip()]

    with open(out_file, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    print(f"✅ HumanEval saved: {len(lines)} official tasks -> '{out_file}'")
    return len(lines)


def fetch_gsm8k(output_dir: str = "evaluation-config/benchmarks/gsm8k") -> int:
    """Download official GSM8K math dataset (1,319 problems)."""
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "validation.jsonl")
    url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"

    print(f"📥 Downloading GSM8K from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_text = resp.read().decode("utf-8")

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    with open(out_file, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    print(f"✅ GSM8K saved: {len(lines)} official math problems -> '{out_file}'")
    return len(lines)


def fetch_arc(output_dir: str = "evaluation-config/benchmarks/arc") -> int:
    """Download official ARC (AI2 Reasoning Challenge) from Hugging Face mirror."""
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "validation.jsonl")
    # Fetch ARC-Challenge test split via Hugging Face Server API
    url = "https://datasets-server.huggingface.co/rows?dataset=allenai%2Fai2_arc&config=ARC-Challenge&split=test&offset=0&limit=100"

    print(f"📥 Downloading ARC-Challenge from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    formatted = []
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for row in data.get("rows", []):
                r = row.get("row", {})
                q_text = r.get("question", "")
                choices_obj = r.get("choices", {})
                choices_list = choices_obj.get("text", [])
                ans_key = r.get("answerKey", "A")
                formatted.append(json.dumps({
                    "id": r.get("id", f"arc_{len(formatted)}"),
                    "subset": "ARC-Challenge",
                    "question": q_text,
                    "choices": choices_list,
                    "gold_index": ans_key,
                }))
    except Exception as e:
        print(f"⚠️  HF Server request note: {e}")

    if formatted:
        with open(out_file, "w", encoding="utf-8") as f:
            for fl in formatted:
                f.write(fl + "\n")
        print(f"✅ ARC-Challenge saved: {len(formatted)} official questions -> '{out_file}'")
    return len(formatted)


def fetch_mmlu(output_dir: str = "evaluation-config/benchmarks/mmlu") -> int:
    """Download official MMLU validation subsets from Hugging Face Server API."""
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "validation.jsonl")
    print(f"📥 Fetching official MMLU subsets from Hugging Face Hub...")

    subjects = [
        "abstract_algebra", "college_computer_science", "college_mathematics",
        "conceptual_physics", "elementary_mathematics", "high_school_biology",
        "high_school_chemistry", "high_school_physics", "machine_learning",
        "formal_logic", "philosophy", "world_religions", "econometrics", "sociology"
    ]

    total_q = 0
    records = []

    for subj in subjects:
        api_url = f"https://datasets-server.huggingface.co/rows?dataset=cais%2Fmmlu&config={subj}&split=val&offset=0&limit=100"
        try:
            req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                for row in data.get("rows", []):
                    r = row.get("row", {})
                    q = r.get("question", "")
                    choices = r.get("choices", [])
                    ans = r.get("answer", 0)
                    records.append(json.dumps({
                        "id": f"mmlu_{subj}_{total_q}",
                        "subject": subj,
                        "question": q,
                        "choices": choices,
                        "gold_index": ans,
                    }))
                    total_q += 1
        except Exception:
            pass

    if records:
        with open(out_file, "w", encoding="utf-8") as out_f:
            for rec in records:
                out_f.write(rec + "\n")
        print(f"✅ MMLU saved: {total_q} official questions across {len(subjects)} subjects -> '{out_file}'")
    return total_q


def fetch_hellaswag(output_dir: str = "evaluation-config/benchmarks/hellaswag") -> int:
    """Download official HellaSwag validation dataset."""
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "validation.jsonl")
    url = "https://datasets-server.huggingface.co/rows?dataset=Rowan%2Fhellaswag&config=default&split=validation&offset=0&limit=100"

    print(f"📥 Downloading HellaSwag from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    formatted = []
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for row in data.get("rows", []):
                r = row.get("row", {})
                ctx = r.get("ctx", r.get("ctx_a", "") + " " + r.get("ctx_b", ""))
                endings = r.get("endings", [])
                label = int(r.get("label", 0))
                activity = r.get("activity_label", "activity")
                formatted.append(json.dumps({
                    "id": r.get("ind", f"hellaswag_{len(formatted)}"),
                    "activity_label": activity,
                    "context": ctx,
                    "endings": endings,
                    "label": label,
                }))
    except Exception as e:
        print(f"⚠️  HellaSwag fetch note: {e}")

    if formatted:
        with open(out_file, "w", encoding="utf-8") as f:
            for fl in formatted:
                f.write(fl + "\n")
        print(f"✅ HellaSwag saved: {len(formatted)} official questions -> '{out_file}'")
    return len(formatted)


def fetch_openbookqa(output_dir: str = "evaluation-config/benchmarks/openbookqa") -> int:
    """Download official OpenBookQA dataset."""
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "validation.jsonl")
    url = "https://datasets-server.huggingface.co/rows?dataset=allenai%2Fopenbookqa&config=main&split=test&offset=0&limit=100"

    print(f"📥 Downloading OpenBookQA from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    formatted = []
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for row in data.get("rows", []):
                r = row.get("row", {})
                q_text = r.get("question_stem", "")
                choices_obj = r.get("choices", {})
                choices_list = choices_obj.get("text", [])
                ans_key = r.get("answerKey", "A")
                formatted.append(json.dumps({
                    "id": r.get("id", f"obqa_{len(formatted)}"),
                    "question": q_text,
                    "choices": choices_list,
                    "answerKey": ans_key,
                }))
    except Exception as e:
        print(f"⚠️  OpenBookQA fetch note: {e}")

    if formatted:
        with open(out_file, "w", encoding="utf-8") as f:
            for fl in formatted:
                f.write(fl + "\n")
        print(f"✅ OpenBookQA saved: {len(formatted)} official questions -> '{out_file}'")
    return len(formatted)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official benchmark datasets")
    parser.add_argument("--all", action="store_true", help="Download all available official benchmarks")
    parser.add_argument("--benchmark", type=str, choices=["humaneval", "gsm8k", "mmlu", "arc", "hellaswag", "openbookqa", "all"], default="all")
    args = parser.parse_args()

    print("================================================================")
    print("   📥 DOWNLOADING OFFICIAL FOUNDATION MODEL BENCHMARK SUITES    ")
    print("================================================================\n")

    if args.benchmark in ("humaneval", "all") or args.all:
        try:
            fetch_humaneval()
        except Exception as e:
            print(f"⚠️  Failed to fetch HumanEval: {e}")

    if args.benchmark in ("gsm8k", "all") or args.all:
        try:
            fetch_gsm8k()
        except Exception as e:
            print(f"⚠️  Failed to fetch GSM8K: {e}")

    if args.benchmark in ("arc", "all") or args.all:
        try:
            fetch_arc()
        except Exception as e:
            print(f"⚠️  Failed to fetch ARC: {e}")

    if args.benchmark in ("mmlu", "all") or args.all:
        try:
            fetch_mmlu()
        except Exception as e:
            print(f"⚠️  Failed to fetch MMLU: {e}")

    if args.benchmark in ("hellaswag", "all") or args.all:
        try:
            fetch_hellaswag()
        except Exception as e:
            print(f"⚠️  Failed to fetch HellaSwag: {e}")

    if args.benchmark in ("openbookqa", "all") or args.all:
        try:
            fetch_openbookqa()
        except Exception as e:
            print(f"⚠️  Failed to fetch OpenBookQA: {e}")

    print("\n================================================================")
    print("   🎉 BENCHMARK FETCH COMPLETE!")
    print("================================================================\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
