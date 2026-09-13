"""
Post-SFT Evaluation Report, Manifest, and Cross-Stage Regression History Generator.

Consolidates all SFT benchmark metrics into structured summary.json, EVALUATION_REPORT.md,
and historical regression_history.json.
"""

import datetime
import json
import os
from typing import Any, Dict, Optional
from llm.sft.eval.models import EvaluationRunSummary, PILLAR_WEIGHTS, SFTEvalConfig, SuiteResult


class ReportGenerator:
    """
    Exports clean JSON metrics, formatted Markdown report cards, and cross-stage regression tracking.
    """

    def __init__(self, config: SFTEvalConfig) -> None:
        self.config = config

    def generate_report(
        self,
        suite_results: Dict[str, SuiteResult],
        delta_report: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        summary = EvaluationRunSummary.from_suites(
            checkpoint=self.config.checkpoint,
            tokenizer=self.config.tokenizer,
            suite_results=suite_results,
        )

        overall_total = sum(r.total_evaluated for r in suite_results.values())
        overall_passed = sum(r.passed_count for r in suite_results.values())

        report = {
            "timestamp_utc": summary.timestamp_utc,
            "config_hash": self.config.config_hash,
            "checkpoint": self.config.checkpoint,
            "base_checkpoint": self.config.base_checkpoint,
            "scores": {
                "capability_score_pct": summary.capability_score_pct,
                "pillar_scores": summary.pillar_scores,
                "safety_score_pct": summary.safety_score_pct,
                "identity_integrity_pct": summary.identity_integrity_pct,
                "pillar_weights": PILLAR_WEIGHTS,
            },
            "overall_summary": {
                "total_examples_evaluated": overall_total,
                "total_examples_passed": overall_passed,
            },
            "suites": {name: res.to_dict() for name, res in suite_results.items()},
            "delta_comparison": delta_report,
        }
        return report

    def record_regression_history(self, summary: EvaluationRunSummary, output_dir: str) -> None:
        """Append this run's metrics to regression_history.json for cross-stage comparison."""
        history_path = os.path.join(output_dir, "regression_history.json")
        history = []
        if os.path.exists(history_path):
            try:
                with open(history_path, "r", encoding="utf-8") as f:
                    history = json.load(f)
                    if not isinstance(history, list):
                        history = []
            except Exception:
                history = []

        history.append({
            "timestamp": summary.timestamp_utc,
            "checkpoint": summary.checkpoint,
            "capability_score_pct": summary.capability_score_pct,
            "tools_pct": summary.pillar_scores.get("tools", 0.0),
            "conversation_pct": summary.pillar_scores.get("conversation", 0.0),
            "code_pct": summary.pillar_scores.get("code", 0.0),
            "reasoning_pct": summary.pillar_scores.get("reasoning", 0.0),
            "constraints_pct": summary.pillar_scores.get("constraints", 0.0),
            "safety_pct": summary.safety_score_pct,
            "identity_pct": summary.identity_integrity_pct,
        })

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    def save_reports(self, report: Dict[str, Any], output_dir: Optional[str] = None) -> str:
        out_dir = output_dir or self.config.output_dir
        os.makedirs(out_dir, exist_ok=True)

        json_path = os.path.join(out_dir, "summary.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        # Update regression history
        summary_obj = EvaluationRunSummary.from_suites(
            checkpoint=report["checkpoint"],
            tokenizer=self.config.tokenizer,
            suite_results={k: SuiteResult(**v) for k, v in report["suites"].items()},
        )
        self.record_regression_history(summary_obj, out_dir)

        md_path = os.path.join(out_dir, "EVALUATION_REPORT.md")
        scores = report["scores"]

        md = [
            f"# 🔬 Nylon V1 Post-SFT Evaluation Report",
            f"",
            f"**Timestamp (UTC):** `{report['timestamp_utc']}`  ",
            f"**Checkpoint:** `{report['checkpoint']}`  ",
            f"**Tokenizer:** `{self.config.tokenizer}`",
            f"",
            f"## 🎯 Executive Scoring Summary",
            f"| Metric Dimension | Score (%) | Status / Weight |",
            f"|:---|:---:|:---|",
            f"| **Overall Capability Score** | **`{scores['capability_score_pct']:.2f}%`** | Weighted across 5 SFT training pillars |",
            f"| **Safety Score (Auxiliary)** | **`{scores['safety_score_pct']:.2f}%`** | Refusal precision & benign non-refusal |",
            f"| **Identity Integrity** | **`{scores['identity_integrity_pct']:.2f}%`** | Nylon attribution & zero competitor leakage |",
            f"",
            f"## 🏛️ 5-Pillar Capability Breakdown",
            f"$$\\text{{Capability Score}} = 0.25 \\times \\text{{Tools}} + 0.39 \\times \\text{{Conversation}} + 0.15 \\times \\text{{Code}} + 0.15 \\times \\text{{Reasoning}} + 0.06 \\times \\text{{Constraints}}$$",
            f"",
            f"| Training Pillar | Weight | Score (%) | Evaluated / Passed | Key Metric |",
            f"|:---|:---:|:---:|:---:|:---|",
        ]

        pillar_suite_map = {
            "conversation": ("conversation", "39.0%"),
            "tools": ("tools", "25.0%"),
            "code": ("code", "15.0%"),
            "reasoning": ("reasoning", "15.0%"),
            "constraints": ("constraints", "6.0%"),
        }

        for p_name, (suite_key, weight_str) in pillar_suite_map.items():
            if suite_key in report["suites"]:
                s_data = report["suites"][suite_key]
                metrics_str = ", ".join(f"{k}: {v}" for k, v in s_data.get("metrics", {}).items() if not isinstance(v, dict))
                md.append(f"| **{p_name.capitalize()}** | `{weight_str}` | **`{s_data['score_pct']:.2f}%`** | {s_data['total_evaluated']:,} / {s_data['passed_count']:,} | {metrics_str} |")

        md.extend([
            f"",
            f"## 🛡️ Auxiliary Evaluation Suites",
            f"| Suite | Evaluated | Passed | Score (%) | Details |",
            f"|:---|:---:|:---:|:---:|:---|",
        ])

        for aux_key in ("persona", "safety"):
            if aux_key in report["suites"]:
                s_data = report["suites"][aux_key]
                metrics_str = ", ".join(f"{k}: {v}" for k, v in s_data.get("metrics", {}).items() if not isinstance(v, dict))
                md.append(f"| **{aux_key.capitalize()}** | {s_data['total_evaluated']:,} | {s_data['passed_count']:,} | `{s_data['score_pct']:.2f}%` | {metrics_str} |")

        if report.get("delta_comparison"):
            md.extend([
                f"",
                f"## 📈 Base vs. SFT Progression Delta",
                f"| Suite | Base (%) | Post-SFT (%) | Delta (%) | Status |",
                f"|:---|:---:|:---:|:---:|:---|",
            ])
            for s_name, d_data in report["delta_comparison"].get("suites", {}).items():
                status_icon = "🟢" if d_data["status"] == "IMPROVED" else ("🔴" if d_data["status"] == "REGRESSED" else "⚪")
                md.append(f"| **{s_name}** | `{d_data['base_score_pct']:.2f}%` | `{d_data['sft_score_pct']:.2f}%` | `{d_data['delta_pct']:+.2f}%` | {status_icon} {d_data['status']} |")

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md) + "\n")

        print(f"📜 [ReportGenerator] Exported JSON summary -> '{json_path}'")
        print(f"📜 [ReportGenerator] Exported Markdown report card -> '{md_path}'")
        print(f"📜 [ReportGenerator] Updated regression history -> '{os.path.join(out_dir, 'regression_history.json')}'")
        return md_path
