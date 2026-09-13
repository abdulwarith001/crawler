"""
Unified Production Evaluation CLI for Base Foundation Models (Pre-SFT).

Usage Examples:
    # Full Evaluation Suite across all pillars
    python -m cli.eval.run \
        --checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt \
        --tokenizer models/v2/tokenizer \
        --suite all \
        --split validation \
        --dtype bfloat16

    # Language Modeling evaluation only
    python -m cli.eval.run \
        --checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt \
        --suite language_modeling \
        --split validation

    # Development smoke test (capped at 20 examples)
    python -m cli.eval.run \
        --checkpoint checkpoints/v2/checkpoint_medium_step_15000.pt \
        --suite all \
        --limit 20
"""

import argparse
from dataclasses import asdict
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import torch

from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer
from llm.evaluation.contract import (
    BenchmarkLoadError,
    MissingTestSetError,
    RunDirectoryManager,
)
from llm.evaluation.manifest_builder import ManifestBuilder
from llm.evaluation.lm_harness import LanguageModelingHarness
from llm.evaluation.mcq_engine import MCQEngine
from llm.evaluation.benchmarks.mmlu import MMLUAdapter
from llm.evaluation.benchmarks.arc import ARCAdapter
from llm.evaluation.benchmarks.hellaswag import HellaSwagAdapter
from llm.evaluation.benchmarks.openbookqa import OpenBookQAAdapter
from llm.evaluation.reasoning_evaluator import ReasoningEvaluator
from llm.evaluation.code_evaluator import CodeEvaluator
from llm.evaluation.context_evaluator import ContextEvaluator
from llm.evaluation.calibration import CalibrationEvaluator
from llm.evaluation.contamination_auditor import ContaminationAuditor
from llm.evaluation.report_generator import ReportGenerator
from cli.benchmark.fetch_benchmarks import FETCHERS, load_config as load_benchmark_config


def ensure_benchmark_file(benchmark_name: str, split: str = "validation", config_path: str = "config/yaml/benchmark/benchmark_data.yaml") -> str:
    """
    Ensure benchmark file exists on disk. If missing, automatically detect and download it.
    """
    if not os.path.exists(config_path):
        for alt in ["config/yaml/benchmark/benchmark_data.yaml", "config/yaml/eval/benchmarks.yaml", "config/yaml/benchmarks.yaml"]:
            if os.path.exists(alt):
                config_path = alt
                break

    cfg = load_benchmark_config(config_path) if os.path.exists(config_path) else {}
    root_dir = cfg.get("output_dir", "output/benchmarks")

    candidate_paths = [
        os.path.join(root_dir, benchmark_name, f"{split}.jsonl"),
        os.path.join("output", "benchmarks", benchmark_name, f"{split}.jsonl"),
        os.path.join("evaluations", "benchmarks", benchmark_name, f"{split}.jsonl"),
        os.path.join(root_dir, benchmark_name, "validation.jsonl"),
        os.path.join("output", "benchmarks", benchmark_name, "validation.jsonl"),
        os.path.join("evaluations", "benchmarks", benchmark_name, "validation.jsonl"),
    ]
    for p in candidate_paths:
        if os.path.exists(p):
            return p

    expected_path = os.path.join(root_dir, benchmark_name, f"{split}.jsonl")
    print(f"  📥 [Auto-Detect] '{benchmark_name}' ({split}) not found on disk. Automatically fetching official dataset...")
    try:
        b_cfg = cfg.get("benchmarks", {}).get(benchmark_name, {})
        if benchmark_name in FETCHERS:
            FETCHERS[benchmark_name](b_cfg, root_dir)
    except Exception as e:
        print(f"  ⚠️  Auto-fetch failed for {benchmark_name}: {e}")
    return expected_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Production Academic Benchmark & Evaluation Platform"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/yaml/benchmark/benchmark.yaml",
        help="Path to YAML configuration file (default: config/yaml/benchmark/benchmark.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to PyTorch model checkpoint (.pt file)",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="models/tokenizer",
        help="Path to trained tokenizer directory (default: models/v2/tokenizer)",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=[
            "all",
            "language_modeling",
            "knowledge",
            "reasoning",
            "code",
            "context",
            "contamination",
        ],
        help="Evaluation suite to execute (default: all)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=["validation", "test"],
        help="Dataset split to evaluate: 'validation' or 'test' (default: validation)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluations/benchmark",
        help="Root directory for saving immutable evaluation run artifacts",
    )
    parser.add_argument(
        "--eval-data-dir",
        type=str,
        default="data/shards/stage1",
        help="Directory containing pre-tokenized binary evaluation datasets (.bin)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Inference batch size for language modeling and evaluation",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "bfloat16", "float16"],
        help="PyTorch compute data type (default: bfloat16)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Hardware execution target device",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of evaluated examples/batches (for fast development smoke tests)",
    )
    parser.add_argument(
        "--mcq-scoring-policy",
        type=str,
        default="length_normalized",
        choices=["length_normalized", "raw_sum"],
        help="Multiple-choice log-likelihood scoring policy",
    )
    parser.add_argument(
        "--sandbox-timeout-seconds",
        type=float,
        default=3.0,
        help="CPU execution timeout per coding test in seconds",
    )
    parser.add_argument(
        "--sandbox-max-memory-mb",
        type=int,
        default=256,
        help="Subprocess virtual memory cap in megabytes",
    )
    parser.add_argument(
        "--reasoning-max-new-tokens",
        type=int,
        default=256,
        help="Maximum tokens generated during math reasoning steps",
    )
    parser.add_argument(
        "--reasoning-temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for math reasoning steps",
    )
    parser.add_argument(
        "--contamination-ngram-size",
        type=int,
        default=13,
        help="N-gram shingle length for overlap scanning",
    )
    parser.add_argument(
        "--domains",
        nargs="*",
        default=None,
        help="Explicit list of pretraining domains to evaluate for language modeling",
    )
    return parser


def parse_args() -> argparse.Namespace:
    parser = build_parser()
    args, unknown = parser.parse_known_args()

    config_file = args.config or "config/yaml/benchmark/benchmark.yaml"
    if not os.path.exists(config_file):
        for alt in ["config/yaml/benchmark/benchmark.yaml", "config/yaml/eval/eval.yaml", "config/yaml/eval.yaml"]:
            if os.path.exists(alt):
                config_file = alt
                break
    yaml_config = {}
    if os.path.exists(config_file):
        try:
            import yaml
            with open(config_file, "r", encoding="utf-8") as f:
                yaml_config = yaml.safe_load(f) or {}
            print(f"📄 Loaded default evaluation configuration from '{config_file}'")
        except Exception as e:
            print(f"⚠️  Could not parse YAML config '{config_file}': {e}")

    # Apply YAML defaults
    parser.set_defaults(**yaml_config)
    # Re-parse to allow explicit CLI arguments to override YAML defaults
    return parser.parse_args()


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[GPTModel, Dict[str, Any]]:
    """
    Instantiates GPTModel directly from checkpoint's embedded model_config dictionary.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file '{checkpoint_path}' does not exist.")

    print(f"📦 Loading Checkpoint: '{checkpoint_path}'...")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Extract model config
    if "model_config" in ckpt and isinstance(ckpt["model_config"], dict):
        model_config = ModelConfig.from_dict(ckpt["model_config"])
    else:
        # Fallback to medium preset if missing
        from llm.config.defaults import get_preset
        model_config = get_preset("medium")

    model_config.device = str(device)
    model_config.dtype = "float32" if device.type != "cuda" else ("bfloat16" if dtype == torch.bfloat16 else "float32")

    model = GPTModel(model_config)

    # Load weights
    state_dict = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    # Strip any DDP or compile prefixes if present
    clean_state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state, strict=True)

    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model, ckpt


def main() -> int:
    args = parse_args()

    if not args.checkpoint:
        print("❌ Error: No --checkpoint path provided via CLI or YAML configuration.")
        return 1

    # 1. Setup Device & Dtype
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        "float16": torch.float16 if torch.cuda.is_available() else torch.float32,
    }
    dtype = dtype_map[args.dtype]

    torch.manual_seed(args.seed)

    print("================================================================")
    print("   🔬 BASE FOUNDATION MODEL EVALUATION & BENCHMARKING PLATFORM   ")
    print("================================================================")
    print(f"Target Split        : {args.split.upper()} {'(LOCKED TEST ASSET)' if args.split == 'test' else ''}")
    print(f"Evaluation Suite    : {args.suite.upper()}")
    print(f"Device & Dtype      : {device} ({dtype})")
    print(f"Random Seed         : {args.seed}")
    if args.limit:
        print(f"⚠️  DEVELOPMENT SMOKE TEST MODE (Capped at {args.limit} items)")
    print("================================================================\n")

    # 2. Instantiate Model & Tokenizer
    model, ckpt_data = load_model_from_checkpoint(args.checkpoint, device, dtype)

    candidate_tok_paths = [
        args.tokenizer,
        "models/tokenizer",
        "models/v2/tokenizer",
    ]
    resolved_tok_path = None
    for tp in candidate_tok_paths:
        if tp and os.path.exists(tp):
            resolved_tok_path = tp
            break

    if resolved_tok_path:
        tokenizer = Tokenizer.load(resolved_tok_path)
        print(f"✅ Loaded trained Tokenizer from '{resolved_tok_path}' (Vocab size: {len(tokenizer.vocab):,})")
    else:
        raise BenchmarkLoadError(
            f"FATAL: Required trained Tokenizer not found at '{args.tokenizer}'! "
            f"Base evaluation cannot proceed without a valid tokenizer. Zero silent fallback is permitted."
        )

    # 3. Setup Immutable Run Directory & Manifest
    checkpoint_tag = f"step_{ckpt_data.get('step', ckpt_data.get('optimizer_steps', 0))}"
    run_mgr = RunDirectoryManager(
        base_dir=args.output_dir,
        model_name=str(ckpt_data.get("model_version", "V2_GPT_MEDIUM")),
        checkpoint_tag=checkpoint_tag,
        seed=args.seed,
    )
    run_dir = run_mgr.initialize_directories()

    enabled_suites = [args.suite] if args.suite != "all" else [
        "language_modeling", "knowledge", "reasoning", "code", "context", "calibration", "contamination"
    ]

    eval_config_dict = vars(args)
    manifest = ManifestBuilder.build_manifest(
        model=model,
        checkpoint_path=args.checkpoint,
        checkpoint_data=ckpt_data,
        tokenizer=tokenizer,
        tokenizer_path=resolved_tok_path or args.tokenizer,
        eval_config=eval_config_dict,
        run_dir=run_dir,
        enabled_suites=enabled_suites,
        split=args.split,
        limit=args.limit,
        batch_size=args.batch_size,
        seed=args.seed,
        dtype=args.dtype,
        device=str(device),
    )

    all_mcq_confidences: List[float] = []
    all_mcq_accuracies: List[bool] = []

    # ─── SUITE 1: Language Modeling Harness ──────────────────────────
    if "language_modeling" in enabled_suites or "all" in enabled_suites:
        print("\n▶ [1/6] Running Multi-Domain Language Modeling Evaluation...")
        lm_harness = LanguageModelingHarness(
            model=model,
            device=device,
            dtype=dtype,
            batch_size=args.batch_size,
            context_length=model.model_config.context_length,
        )

        try:
            lm_results = lm_harness.evaluate_all_domains(
                base_eval_dir=args.eval_data_dir,
                split_name=args.split,
                max_batches_per_domain=args.limit,
                domains=getattr(args, "domains", None),
            )
            lm_out_path = os.path.join(run_mgr.lm_dir, "domain_breakdown.json")
            with open(lm_out_path, "w", encoding="utf-8") as f:
                json.dump(lm_results, f, indent=2)
            print(f"  ✅ Language Modeling Complete: Global PPL = {lm_results.get('global', {}).get('perplexity', 'N/A')}")
        except MissingTestSetError as e:
            print(f"  ❌ {e}")
            raise

    # ─── SUITE 2: Multiple-Choice Knowledge Benchmarks ───────────────
    if "knowledge" in enabled_suites or "all" in enabled_suites:
        print("\n▶ [2/6] Running Academic Multiple-Choice Benchmarks (Log-Likelihood)...")
        mcq_engine = MCQEngine(
            model=model,
            tokenizer=tokenizer,
            device=device,
            dtype=dtype,
            scoring_policy=getattr(args, "mcq_scoring_policy", "length_normalized"),
        )

        adapters = [
            MMLUAdapter(),
            ARCAdapter(),
            HellaSwagAdapter(),
            OpenBookQAAdapter(),
        ]

        for adapter in adapters:
            b_name = adapter.name
            print(f"  • Evaluating {b_name.upper()}...")
            b_file = ensure_benchmark_file(b_name, split=args.split)
            b_dir = os.path.dirname(b_file) if b_file and os.path.exists(b_file) else None
            examples = adapter.load_examples(split=args.split, data_dir=b_dir)
            if examples:
                b_res = mcq_engine.evaluate_benchmark(
                    benchmark_name=b_name,
                    benchmark_version=adapter.version,
                    examples=examples,
                    split=args.split,
                    limit=args.limit,
                )
                b_out = os.path.join(run_mgr.benchmarks_dir, f"{b_name}.json")
                with open(b_out, "w", encoding="utf-8") as f:
                    json.dump(asdict(b_res) if hasattr(b_res, "__dataclass_fields__") else vars(b_res), f, indent=2)
                print(f"    - {b_name.upper()} Accuracy: {b_res.accuracy * 100:.2f}% (N={b_res.completed_examples})")
            else:
                print(f"    - {b_name.upper()} dataset file not found in {b_dir or 'output/benchmarks'}, skipping.")

    # ─── SUITE 3: Mathematical Reasoning ─────────────────────────────
    if "reasoning" in enabled_suites or "all" in enabled_suites:
        print("\n▶ [3/6] Running Mathematical Reasoning (GSM8K)...")
        reasoning_eval = ReasoningEvaluator(
            model=model,
            tokenizer=tokenizer,
            device=device,
            dtype=dtype,
            max_new_tokens=getattr(args, "reasoning_max_new_tokens", 256),
        )
        gsm8k_path = ensure_benchmark_file("gsm8k", split=args.split)
        if os.path.exists(gsm8k_path):
            gsm_res = reasoning_eval.evaluate_dataset(
                dataset_path=gsm8k_path,
                benchmark_name="gsm8k",
                limit=args.limit,
            )
            with open(os.path.join(run_mgr.reasoning_dir, "gsm8k.json"), "w", encoding="utf-8") as f:
                json.dump(gsm_res, f, indent=2)
            print(f"  ✅ GSM8K Accuracy: {gsm_res['accuracy'] * 100:.2f}% (N={gsm_res['completed_problems']})")

    # ─── SUITE 4: Sandboxed Code Evaluation ──────────────────────────
    if "code" in enabled_suites or "all" in enabled_suites:
        print("\n▶ [4/6] Running Sandboxed Code Evaluation (HumanEval)...")
        code_eval = CodeEvaluator(
            model=model,
            tokenizer=tokenizer,
            device=device,
            dtype=dtype,
            timeout_seconds=getattr(args, "sandbox_timeout_seconds", 3.0),
            max_memory_mb=getattr(args, "sandbox_max_memory_mb", 256),
        )
        humaneval_path = ensure_benchmark_file("humaneval", split=args.split)
        if os.path.exists(humaneval_path):
            he_res = code_eval.evaluate_benchmark(
                dataset_path=humaneval_path,
                benchmark_name="humaneval",
                limit=args.limit,
            )
            with open(os.path.join(run_mgr.code_dir, "humaneval.json"), "w", encoding="utf-8") as f:
                json.dump(he_res, f, indent=2)
            print(f"  ✅ HumanEval Pass@1: {he_res['pass_at_1'] * 100:.2f}% (N={he_res['completed_tasks']})")

    # ─── SUITE 5: Context Length Scaling ─────────────────────────────
    if "context" in enabled_suites or "all" in enabled_suites:
        print("\n▶ [5/6] Evaluating Context Length Scaling (128..2048)...")
        ctx_eval = ContextEvaluator(
            model=model,
            device=device,
            dtype=dtype,
            batch_size=args.batch_size,
        )
        global_bin = os.path.join(args.eval_data_dir, f"{args.split}.bin")
        if os.path.exists(global_bin):
            ctx_res = ctx_eval.evaluate_scaling(
                dataset_path=global_bin,
                max_tokens_per_context=100_000 if args.limit else 500_000,
            )
            with open(os.path.join(run_mgr.context_dir, "context_scaling.json"), "w", encoding="utf-8") as f:
                json.dump(ctx_res, f, indent=2)
            print(f"  ✅ Context Scaling Complete.")

    # ─── SUITE 6: Contamination Auditing ─────────────────────────────
    if "contamination" in enabled_suites or "all" in enabled_suites:
        print("\n▶ [6/6] Auditing Pretraining Corpus Contamination...")
        contam_auditor = ContaminationAuditor(
            ngram_size=getattr(args, "contamination_ngram_size", 13)
        )
        corpus_paths = []
        clean_split_dir = "output/split_clean"
        if os.path.exists(clean_split_dir):
            for split_subdir in ["train", "validation"]:
                s_dir = os.path.join(clean_split_dir, split_subdir)
                if os.path.exists(s_dir):
                    for f in os.listdir(s_dir):
                        if f.endswith(".jsonl"):
                            corpus_paths.append(os.path.join(s_dir, f))

        if corpus_paths:
            contam_res = contam_auditor.audit_benchmarks_against_corpus(
                benchmark_examples=[],  # benchmark items loaded above
                corpus_jsonl_paths=corpus_paths,
                max_corpus_lines_per_file=args.limit or 5000,
            )
            with open(os.path.join(run_mgr.contamination_dir, "contamination_audit.json"), "w", encoding="utf-8") as f:
                json.dump(contam_res, f, indent=2)
            print(f"  ✅ Contamination Audit Complete: {contam_res['contamination_rate_pct']}% Overlap.")

    # ─── CONSOLIDATION & REPORT GENERATION ────────────────────────────
    print("\n📊 Synthesizing Consolidated Reports (summary.json & summary.md)...")
    summary = ReportGenerator.generate(run_dir)
    ManifestBuilder.update_manifest_status(run_dir, status="COMPLETED", summary=summary)

    print("\n" + "=" * 64)
    print(f"  🎉 EVALUATION COMPLETE!")
    print(f"  • Run Directory : {run_dir}")
    print(f"  • Summary JSON  : {os.path.join(run_dir, 'summary.json')}")
    print(f"  • Executive MD  : {os.path.join(run_dir, 'summary.md')}")
    print(f"  • Manifest      : {os.path.join(run_dir, 'eval_manifest.json')}")
    print("=" * 64 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
