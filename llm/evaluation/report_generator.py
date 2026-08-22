"""
ReportGenerator: Consolidates all evaluation metrics into summary.json and summary.md.
"""

from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, List, Optional


class ReportGenerator:
    """
    Generates unified machine-readable JSON and human-readable Markdown reports.
    """

    @staticmethod
    def generate(run_dir: str) -> Dict[str, Any]:
        """
        Scan run_dir, load all subsystem JSON results, and emit summary.json and summary.md.
        """
        manifest_path = os.path.join(run_dir, "eval_manifest.json")
        manifest: Dict[str, Any] = {}
        if os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)

        summary: Dict[str, Any] = {
            "run_id": manifest.get("run_id", os.path.basename(run_dir)),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_name": manifest.get("model", {}).get("model_name", "GPTModel"),
            "checkpoint_step": manifest.get("model", {}).get("checkpoint_step", 0),
            "checkpoint_sha256": manifest.get("model", {}).get("checkpoint_sha256", "unknown"),
            "split": manifest.get("configuration", {}).get("split", "validation"),
            "language_modeling": {},
            "benchmarks": {},
            "reasoning": {},
            "code": {},
            "context_scaling": {},
            "calibration": {},
            "contamination": {},
            "diagnostics": {},
        }

        # 1. Language Modeling
        lm_file = os.path.join(run_dir, "language_modeling", "domain_breakdown.json")
        if os.path.exists(lm_file):
            with open(lm_file, "r", encoding="utf-8") as f:
                summary["language_modeling"] = json.load(f)

        # 2. Benchmarks (MMLU, ARC, HellaSwag, OpenBookQA)
        benchmarks_dir = os.path.join(run_dir, "benchmarks")
        if os.path.exists(benchmarks_dir):
            for b_file in os.listdir(benchmarks_dir):
                if b_file.endswith(".json"):
                    b_name = b_file.replace(".json", "")
                    with open(os.path.join(benchmarks_dir, b_file), "r", encoding="utf-8") as f:
                        summary["benchmarks"][b_name] = json.load(f)

        # 3. Reasoning
        reasoning_file = os.path.join(run_dir, "reasoning", "gsm8k.json")
        if os.path.exists(reasoning_file):
            with open(reasoning_file, "r", encoding="utf-8") as f:
                summary["reasoning"]["gsm8k"] = json.load(f)

        # 4. Code
        code_file = os.path.join(run_dir, "code", "humaneval.json")
        if os.path.exists(code_file):
            with open(code_file, "r", encoding="utf-8") as f:
                summary["code"]["humaneval"] = json.load(f)

        # 5. Context
        ctx_file = os.path.join(run_dir, "context_length", "context_scaling.json")
        if os.path.exists(ctx_file):
            with open(ctx_file, "r", encoding="utf-8") as f:
                summary["context_scaling"] = json.load(f)

        # 6. Calibration
        calib_file = os.path.join(run_dir, "calibration", "calibration_metrics.json")
        if os.path.exists(calib_file):
            with open(calib_file, "r", encoding="utf-8") as f:
                summary["calibration"] = json.load(f)

        # 7. Contamination
        contam_file = os.path.join(run_dir, "contamination", "contamination_audit.json")
        if os.path.exists(contam_file):
            with open(contam_file, "r", encoding="utf-8") as f:
                summary["contamination"] = json.load(f)

        # Save summary.json
        summary_json_path = os.path.join(run_dir, "summary.json")
        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Generate summary.md
        md_content = ReportGenerator._format_markdown(summary, manifest)
        summary_md_path = os.path.join(run_dir, "summary.md")
        with open(summary_md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        return summary

    @staticmethod
    def _format_markdown(summary: Dict[str, Any], manifest: Dict[str, Any]) -> str:
        """Format markdown executive report."""
        m_info = manifest.get("model", {})
        env_info = manifest.get("environment", {})

        md = []
        md.append(f"# 📊 Base Model Evaluation Report: `{summary['model_name']}`")
        md.append(f"> **Run ID:** `{summary['run_id']}` | **Split:** `{summary['split'].upper()}` | **Generated:** `{summary['generated_at_utc']}`\n")

        md.append("## 1. Executive Summary")
        md.append("| Evaluation Pillar | Primary Metric | Score | Sample Count / Tokens | Status |")
        md.append("|---|---|---|---|---|")

        # LM
        global_lm = summary.get("language_modeling", {}).get("global", {})
        if global_lm:
            ppl = global_lm.get("perplexity", "N/A")
            loss = global_lm.get("cross_entropy_loss", "N/A")
            tokens = global_lm.get("total_tokens_evaluated", 0)
            md.append(f"| **Language Modeling** | Perplexity (Cross Entropy) | **{ppl}** (Loss: {loss}) | {tokens:,} tokens | ✅ Evaluated |")

        # Knowledge Benchmarks
        benchs = summary.get("benchmarks", {})
        for b_name, b_data in benchs.items():
            acc = b_data.get("accuracy", "N/A")
            acc_pct = f"{acc * 100:.2f}%" if isinstance(acc, (int, float)) else str(acc)
            n_samples = b_data.get("completed_examples", b_data.get("total_examples", 0))
            md.append(f"| **Knowledge: {b_name.upper()}** | Log-Likelihood Accuracy | **{acc_pct}** | {n_samples:,} questions | ✅ Evaluated |")

        # Reasoning
        gsm = summary.get("reasoning", {}).get("gsm8k", {})
        if gsm:
            g_acc = gsm.get("accuracy", 0.0)
            g_n = gsm.get("completed_problems", 0)
            md.append(f"| **Reasoning: GSM8K** | Exact Match Accuracy | **{g_acc * 100:.2f}%** | {g_n:,} problems | ✅ Evaluated |")

        # Code
        code = summary.get("code", {}).get("humaneval", {})
        if code:
            pass1 = code.get("pass_at_1", 0.0)
            c_n = code.get("completed_tasks", 0)
            md.append(f"| **Code: HumanEval** | Pass@1 (Sandboxed) | **{pass1 * 100:.2f}%** | {c_n:,} tasks | ✅ Evaluated |")

        md.append("\n---\n")

        # 2. Multi-Domain Language Modeling Breakdown
        domains = summary.get("language_modeling", {}).get("domains", {})
        if domains:
            md.append("## 2. Multi-Domain Language Modeling Breakdown")
            md.append("| Domain Source | Evaluated Tokens | Cross-Entropy Loss | Perplexity | Std Error |")
            md.append("|---|---|---|---|---|")
            for d_name, d_res in sorted(domains.items()):
                d_tok = d_res.get("total_tokens_evaluated", 0)
                d_loss = d_res.get("cross_entropy_loss", 0.0)
                d_ppl = d_res.get("perplexity", 0.0)
                d_err = d_res.get("loss_standard_error", "-")
                md.append(f"| `{d_name}` | {d_tok:,} | {d_loss:.4f} | **{d_ppl:.2f}** | {d_err} |")
            md.append("\n---\n")

        # 3. Reproducibility & Integrity Manifest
        md.append("## 3. Cryptographic Reproducibility Manifest")
        md.append(f"- **Checkpoint Path:** `{m_info.get('checkpoint_path', 'N/A')}`")
        md.append(f"- **Checkpoint SHA-256:** `{m_info.get('checkpoint_sha256', 'N/A')}`")
        md.append(f"- **Checkpoint Step:** `{m_info.get('checkpoint_step', 'N/A')}`")
        md.append(f"- **Tokenizer SHA-256:** `{manifest.get('tokenizer', {}).get('tokenizer_sha256', 'N/A')}`")
        md.append(f"- **Evaluation Config SHA-256:** `{manifest.get('configuration', {}).get('config_sha256', 'N/A')}`")
        md.append(f"- **Git Commit SHA:** `{env_info.get('git_commit_sha', 'N/A')}` (Dirty: `{env_info.get('git_is_dirty', False)}`)")
        md.append(f"- **Hardware Platform:** `{env_info.get('gpu_model', 'CPU')}` (Count: `{env_info.get('gpu_count', 0)}`, CUDA: `{env_info.get('cuda_version', 'N/A')}`)")
        md.append(f"- **Execution Seed:** `{env_info.get('seed', 42)}` | **Dtype:** `{env_info.get('dtype', 'bfloat16')}`")

        return "\n".join(md)
