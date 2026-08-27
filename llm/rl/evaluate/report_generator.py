"""
Scientific report generator for Stage 4 Verifiable Reasoning RL.
Produces structured report.json and publication-grade Markdown reports.
"""

from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, Optional
from .evaluator import EvaluationMetrics


class ResearchReportGenerator:
    """
    Generates structured scientific reports comparing Baseline vs Stage 4.
    """

    @staticmethod
    def generate_report(
        run_id: str,
        baseline_metrics: EvaluationMetrics,
        rl_metrics: EvaluationMetrics,
        training_stats: Dict[str, Any],
        output_dir: str,
    ) -> Dict[str, Any]:
        os.makedirs(output_dir, exist_ok=True)

        delta_pass_1 = rl_metrics.pass_at_1 - baseline_metrics.pass_at_1
        delta_eventual = rl_metrics.eventual_pass - baseline_metrics.eventual_pass
        total_tokens = training_stats.get("total_tokens", 1)
        learning_efficiency = (delta_eventual / total_tokens) if total_tokens > 0 else 0.0

        domain_deltas = {}
        for d in baseline_metrics.domain_accuracies:
            b_acc = baseline_metrics.domain_accuracies.get(d, 0.0)
            r_acc = rl_metrics.domain_accuracies.get(d, 0.0)
            domain_deltas[d] = r_acc - b_acc

        report_data = {
            "run_id": run_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": {
                "baseline_pass_at_1": baseline_metrics.pass_at_1,
                "rl_pass_at_1": rl_metrics.pass_at_1,
                "delta_pass_at_1": delta_pass_1,
                "baseline_eventual_pass": baseline_metrics.eventual_pass,
                "rl_eventual_pass": rl_metrics.eventual_pass,
                "delta_eventual_pass": delta_eventual,
                "learning_efficiency": learning_efficiency,
            },
            "domain_deltas": domain_deltas,
            "training_stats": training_stats,
            "baseline_metrics": {
                "total_problems": baseline_metrics.total_problems,
                "pass_at_1": baseline_metrics.pass_at_1,
                "eventual_pass": baseline_metrics.eventual_pass,
                "average_attempts": baseline_metrics.average_attempts,
                "domain_accuracies": baseline_metrics.domain_accuracies,
                "attempt_distribution": baseline_metrics.attempt_success_distribution,
            },
            "rl_metrics": {
                "total_problems": rl_metrics.total_problems,
                "pass_at_1": rl_metrics.pass_at_1,
                "eventual_pass": rl_metrics.eventual_pass,
                "average_attempts": rl_metrics.average_attempts,
                "domain_accuracies": rl_metrics.domain_accuracies,
                "attempt_distribution": rl_metrics.attempt_success_distribution,
            },
        }

        # 1. Save report.json
        json_path = os.path.join(output_dir, "report.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)

        # 2. Save report.md
        md_lines = [
            f"# Stage 4: Verifiable Reasoning RL Research Report",
            f"**Run ID:** `{run_id}`  ",
            f"**Generated:** `{report_data['generated_at']}`",
            "",
            "## 1. Executive Summary",
            "| Metric | Baseline (Pre-RL) | Stage 4 (Post-RL) | Delta |",
            "| :--- | :--- | :--- | :--- |",
            f"| **Pass@1 Accuracy** | {baseline_metrics.pass_at_1 * 100:.2f}% | {rl_metrics.pass_at_1 * 100:.2f}% | **{delta_pass_1 * 100:+.2f}%** |",
            f"| **Eventual Pass (Retry)** | {baseline_metrics.eventual_pass * 100:.2f}% | {rl_metrics.eventual_pass * 100:.2f}% | **{delta_eventual * 100:+.2f}%** |",
            f"| **Avg Attempts / Problem** | {baseline_metrics.average_attempts:.2f} | {rl_metrics.average_attempts:.2f} | {rl_metrics.average_attempts - baseline_metrics.average_attempts:+.2f} |",
            f"| **Training Tokens** | - | {total_tokens:,} | - |",
            f"| **Learning Efficiency** | - | `{learning_efficiency:.2e}` Δ/token | - |",
            "",
            "## 2. Domain Breakdown",
            "| Domain | Baseline Acc | Post-RL Acc | Delta |",
            "| :--- | :--- | :--- | :--- |",
        ]

        for d, delta in domain_deltas.items():
            b_acc = baseline_metrics.domain_accuracies.get(d, 0.0)
            r_acc = rl_metrics.domain_accuracies.get(d, 0.0)
            md_lines.append(f"| **{d.capitalize()}** | {b_acc * 100:.2f}% | {r_acc * 100:.2f}% | **{delta * 100:+.2f}%** |")

        md_lines.extend([
            "",
            "## 3. Attempt Success Progression",
            "| Attempt # | Baseline Success Fraction | Post-RL Success Fraction |",
            "| :--- | :--- | :--- |",
        ])
        for k in range(1, 4):
            b_frac = baseline_metrics.attempt_success_distribution.get(k, 0.0)
            r_frac = rl_metrics.attempt_success_distribution.get(k, 0.0)
            md_lines.append(f"| Attempt {k} | {b_frac * 100:.2f}% | {r_frac * 100:.2f}% |")

        md_path = os.path.join(output_dir, "report.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")

        return report_data
