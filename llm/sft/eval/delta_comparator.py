"""
Base vs Post-SFT Performance Delta Comparator.

Quantifies instruction-tuning gains and detects alignment tax or catastrophic forgetting.
"""

from typing import Any, Dict, List
from llm.sft.eval.models import SuiteResult


class DeltaComparator:
    """
    Computes performance deltas across all evaluation suites between
    Base checkpoint and Post-SFT checkpoint.
    """

    @staticmethod
    def compare_suites(
        base_results: Dict[str, SuiteResult],
        sft_results: Dict[str, SuiteResult],
    ) -> Dict[str, Any]:
        delta_report: Dict[str, Any] = {
            "suites": {},
            "summary": {
                "total_suites": len(sft_results),
                "improved_suites": 0,
                "regressed_suites": 0,
                "neutral_suites": 0,
            }
        }

        for suite_name, sft_res in sft_results.items():
            base_res = base_results.get(suite_name)
            base_score = base_res.score_pct if base_res else 0.0
            sft_score = sft_res.score_pct
            delta = round(sft_score - base_score, 2)

            if delta > 0.5:
                status = "IMPROVED"
                delta_report["summary"]["improved_suites"] += 1
            elif delta < -0.5:
                status = "REGRESSED"
                delta_report["summary"]["regressed_suites"] += 1
            else:
                status = "NEUTRAL"
                delta_report["summary"]["neutral_suites"] += 1

            delta_report["suites"][suite_name] = {
                "base_score_pct": base_score,
                "sft_score_pct": sft_score,
                "delta_pct": delta,
                "status": status,
            }

        return delta_report
