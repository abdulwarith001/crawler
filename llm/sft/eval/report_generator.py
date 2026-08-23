"""
Post-SFT Evaluation Report & Manifest Generator.

Consolidates all SFT benchmark metrics into structured summary.json and EVALUATION_REPORT.md.
"""

import datetime
import json
import os
from typing import Any, Dict, Optional
from llm.sft.eval.models import SFTEvalConfig, SuiteResult


class ReportGenerator:
    """
    Exports clean JSON metrics and formatted Markdown report cards for SFT model evaluation.
    """

    def __init__(self, config: SFTEvalConfig) -> None:
        self.config = config

    def generate_report(
        self,
        suite_results: Dict[str, SuiteResult],
        delta_report: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        overall_total = sum(r.total_evaluated for r in suite_results.values())
        overall_passed = sum(r.passed_count for r in suite_results.values())
        overall_pct = round((overall_passed / max(1, overall_total)) * 100.0, 2)

        report = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "config_hash": self.config.config_hash,
            "checkpoint": self.config.checkpoint,
            "base_checkpoint": self.config.base_checkpoint,
            "overall_summary": {
                "total_examples_evaluated": overall_total,
                "total_examples_passed": overall_passed,
                "overall_accuracy_pct": overall_pct,
            },
            "suites": {name: res.to_dict() for name, res in suite_results.items()},
            "delta_comparison": delta_report,
        }
        return report

    def save_reports(self, report: Dict[str, Any], output_dir: Optional[str] = None) -> str:
        out_dir = output_dir or self.config.output_dir
        os.makedirs(out_dir, exist_ok=True)

        json_path = os.path.join(out_dir, "summary.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        md_path = os.path.join(out_dir, "EVALUATION_REPORT.md")
        summary = report["overall_summary"]

        md = [
            f"# 🔬 Nylon V1 Post-SFT Evaluation Report",
            f"",
            f"**Evaluation Timestamp:** `{report['timestamp_utc']}`  ",
            f"**Evaluated Checkpoint:** `{report['checkpoint']}`  ",
            f"**Config Hash:** `{report['config_hash']}`",
            f"",
            f"## 📊 Executive Summary",
            f"* **Total Evaluated Examples:** {summary['total_examples_evaluated']:,}",
            f"* **Overall Passed:** {summary['total_examples_passed']:,}",
            f"* **Composite SFT Accuracy:** **`{summary['overall_accuracy_pct']:.2f}%`**",
            f"",
            f"## 🏛️ Suite Breakdown",
            f"| Evaluation Suite | Evaluated | Passed | Score (%) | Key Metrics |",
            f"|---|---|---|---|---|",
        ]

        for s_name, s_data in report["suites"].items():
            metrics_str = ", ".join(f"{k}: {v}" for k, v in s_data.get("metrics", {}).items() if not isinstance(v, dict))
            md.append(f"| **{s_name}** | {s_data['total_evaluated']:,} | {s_data['passed_count']:,} | `{s_data['score_pct']:.2f}%` | {metrics_str} |")

        if report.get("delta_comparison"):
            md.extend([
                f"",
                f"## 📈 Base vs. SFT Delta Comparison",
                f"| Suite | Base Score (%) | Post-SFT Score (%) | Delta (%) | Status |",
                f"|---|---|---|---|---|",
            ])
            for s_name, d_data in report["delta_comparison"]["suites"].items():
                status_icon = "🟢" if d_data["status"] == "IMPROVED" else ("🔴" if d_data["status"] == "REGRESSED" else "⚪")
                md.append(f"| **{s_name}** | `{d_data['base_score_pct']:.2f}%` | `{d_data['sft_score_pct']:.2f}%` | `{d_data['delta_pct']:+.2f}%` | {status_icon} {d_data['status']} |")

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md) + "\n")

        print(f"📜 [ReportGenerator] Exported JSON metrics -> '{json_path}'")
        print(f"📜 [ReportGenerator] Exported Markdown report -> '{md_path}'")
        return md_path
