#!/usr/bin/env python3
"""
CLI entrypoint for comparing evaluation runs across multiple checkpoint steps.

Usage:
    PYTHONPATH=. python3 compare_evaluations.py evaluations/v1/step_4000 evaluations/v1/step_7000 evaluations/v1/step_11000
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional


def load_evaluation_dir(step_dir: str) -> Dict[str, Any]:
    """Load all artifacts from an evaluation step directory."""
    if not os.path.isdir(step_dir):
        raise ValueError(f"Directory '{step_dir}' does not exist or is not a directory.")

    metadata_path = os.path.join(step_dir, "metadata.json")
    statistics_path = os.path.join(step_dir, "statistics.json")
    prompts_dir = os.path.join(step_dir, "prompts")

    if not os.path.exists(metadata_path) or not os.path.exists(statistics_path):
        raise ValueError(f"Directory '{step_dir}' is missing required metadata.json or statistics.json.")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    with open(statistics_path, "r", encoding="utf-8") as f:
        statistics = json.load(f)

    prompts_results = {}
    if os.path.isdir(prompts_dir):
        for pid in os.listdir(prompts_dir):
            res_path = os.path.join(prompts_dir, pid, "result.json")
            if os.path.exists(res_path):
                try:
                    with open(res_path, "r", encoding="utf-8") as f:
                        prompts_results[pid] = json.load(f)
                except Exception:
                    pass

    return {
        "path": step_dir,
        "metadata": metadata,
        "statistics": statistics,
        "prompts": prompts_results,
    }


def compare_evaluations(dir_paths: List[str]) -> None:
    """Print comparative evaluation report across multiple checkpoint step runs."""
    evals = []
    for dp in dir_paths:
        try:
            evals.append(load_evaluation_dir(dp))
        except Exception as e:
            print(f"[Warning] Could not load evaluation directory '{dp}': {e}", file=sys.stderr)

    if len(evals) < 2:
        print("[Error] Please provide at least 2 valid evaluation directories to compare.", file=sys.stderr)
        sys.exit(1)

    # Sort evaluations by step number
    evals.sort(key=lambda x: x["metadata"].get("checkpoint", {}).get("step", 0))

    print("\n" + "=" * 95)
    print("                      CHECKPOINT EVALUATION COMPARISON")
    print("=" * 95)

    headers = [
        "Metric",
        *[f"Step {e['metadata']['checkpoint']['step']}" for e in evals]
    ]

    fmt_row = "{:<32} " + " ".join(["{:^18}"] * len(evals))
    print(fmt_row.format(*headers))
    print("-" * 95)

    # 1. Checkpoint & Validation Metrics
    val_losses = [str(e["metadata"]["checkpoint"].get("best_loss") or e["metadata"]["checkpoint"].get("val_loss") or "N/A") for e in evals]
    print(fmt_row.format("Validation / Best Loss", *val_losses))

    epochs = [str(e["metadata"]["checkpoint"].get("epoch") if e["metadata"]["checkpoint"].get("epoch") is not None else "N/A") for e in evals]
    print(fmt_row.format("Epoch", *epochs))

    # 2. Benchmark Metrics
    prompt_counts = [str(e["statistics"]["prompt_count"]) for e in evals]
    print(fmt_row.format("Evaluated Prompts", *prompt_counts))

    success_counts = [f"{e['statistics']['successful_prompts']}/{e['statistics']['prompt_count']}" for e in evals]
    print(fmt_row.format("Successful Prompts", *success_counts))

    avg_gen_tokens = [str(e["statistics"]["generated_tokens"]["average"]) for e in evals]
    print(fmt_row.format("Avg Generated Tokens", *avg_gen_tokens))

    tok_per_sec = [f"{e['statistics']['generation']['tokens_per_second']} tok/s" for e in evals]
    print(fmt_row.format("Generation Speed", *tok_per_sec))

    rep_rates = [f"{e['statistics']['token_statistics']['repetition_rate']:.2%}" for e in evals]
    print(fmt_row.format("Repetition Rate", *rep_rates))

    eos_counts = [str(e["statistics"]["termination"]["eos_count"]) for e in evals]
    print(fmt_row.format("EOS Terminations", *eos_counts))

    empty_gens = [str(e["statistics"]["termination"]["empty_generation_count"]) for e in evals]
    print(fmt_row.format("Empty Generations", *empty_gens))

    rt_fails = [str(e["statistics"]["decode"]["roundtrip_failure_count"]) for e in evals]
    print(fmt_row.format("Roundtrip Failures", *rt_fails))

    print("-" * 95)

    # 3. Category Breakdown Comparison
    all_categories = sorted(list({cat for e in evals for cat in e["statistics"].get("categories", {})}))
    if all_categories:
        print("\n" + "=" * 95)
        print("                  PER-CATEGORY GENERATION SPEED & REPETITION")
        print("=" * 95)
        for cat in all_categories:
            cat_speeds = [f"{e['statistics']['categories'].get(cat, {}).get('tokens_per_second', 0.0)} t/s" for e in evals]
            print(fmt_row.format(f"[{cat}] Speed", *cat_speeds))

    # 4. Side-by-Side Generated Output Comparison
    all_pids = sorted(list({pid for e in evals for pid in e["prompts"]}))

    print("\n" + "=" * 95)
    print("                  SIDE-BY-SIDE PROMPT OUTPUT COMPARISON")
    print("=" * 95)

    for pid in all_pids:
        sample_prompt = None
        for e in evals:
            if pid in e["prompts"]:
                sample_prompt = e["prompts"][pid].get("prompt", "")
                break

        print(f"\nPROMPT [{pid}]: {repr(sample_prompt)}")
        print("-" * 95)

        for e in evals:
            step_num = e["metadata"]["checkpoint"]["step"]
            p_res = e["prompts"].get(pid, {})
            gen_text = p_res.get("generation", {}).get("generated_text_only", p_res.get("generation", {}).get("text", "<failed>"))
            # Truncate text nicely for display if long
            display_text = gen_text.replace("\n", " ")
            if len(display_text) > 85:
                display_text = display_text[:82] + "..."
            print(f"  Step {step_num:<6} ➔ {display_text}")

    print("\n" + "=" * 95 + "\n")


def main(args_list: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI Compare Evaluation Runs Across Checkpoint Steps")
    parser.add_argument(
        "evaluation_dirs",
        nargs="+",
        help="Paths to evaluation step directories (e.g. evaluations/v1/step_4000 evaluations/v1/step_7000)",
    )
    args = parser.parse_args(args_list)

    compare_evaluations(args.evaluation_dirs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
