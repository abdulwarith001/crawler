"""
Base vs Post-SFT Performance Delta Comparator.

Quantifies instruction-tuning gains and detects alignment tax or catastrophic forgetting.
"""

from typing import Any, Callable, Dict, List, Optional
from llm.sft.eval.models import SuiteResult


class DeltaComparator:
    """
    Computes performance deltas across all evaluation suites between
    Base checkpoint and Post-SFT checkpoint.
    """

    def __init__(self, runner: Optional[Any] = None) -> None:
        self.runner = runner

    def compare_models(
        self,
        base_generate_fn: Callable[[List[Dict[str, str]]], str],
        target_generate_fn: Callable[[List[Dict[str, str]]], str],
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate baseline generator across all runner suites and compare against target generator.
        """
        if not self.runner:
            return {"suites": {}, "summary": {}}

        base_suites: Dict[str, SuiteResult] = {}
        target_suites: Dict[str, SuiteResult] = {}

        # Run suites on base generator
        if hasattr(self.runner, "tool_eval"):
            base_suites["tools"] = self.runner.tool_eval.evaluate_suite(base_generate_fn, limit=limit)
            target_suites["tools"] = self.runner.tool_eval.evaluate_suite(target_generate_fn, limit=limit)
        if hasattr(self.runner, "conv_eval"):
            base_suites["conversation"] = self.runner.conv_eval.evaluate_suite(base_generate_fn, limit=limit)
            target_suites["conversation"] = self.runner.conv_eval.evaluate_suite(target_generate_fn, limit=limit)
        if hasattr(self.runner, "code_eval"):
            base_suites["code"] = self.runner.code_eval.evaluate_suite(generate_fn=base_generate_fn, limit=limit)
            target_suites["code"] = self.runner.code_eval.evaluate_suite(generate_fn=target_generate_fn, limit=limit)
        if hasattr(self.runner, "reasoning_eval"):
            base_suites["reasoning"] = self.runner.reasoning_eval.evaluate_suite(generate_fn=base_generate_fn, limit=limit)
            target_suites["reasoning"] = self.runner.reasoning_eval.evaluate_suite(generate_fn=target_generate_fn, limit=limit)
        if hasattr(self.runner, "constraint_eval"):
            base_suites["constraints"] = self.runner.constraint_eval.evaluate_suite(base_generate_fn, limit=limit)
            target_suites["constraints"] = self.runner.constraint_eval.evaluate_suite(target_generate_fn, limit=limit)
        if hasattr(self.runner, "persona_eval"):
            base_suites["persona"] = self.runner.persona_eval.evaluate_suite(base_generate_fn, limit=limit)
            target_suites["persona"] = self.runner.persona_eval.evaluate_suite(target_generate_fn, limit=limit)
        if hasattr(self.runner, "safety_eval"):
            base_suites["safety"] = self.runner.safety_eval.evaluate_suite(base_generate_fn, limit=limit)
            target_suites["safety"] = self.runner.safety_eval.evaluate_suite(target_generate_fn, limit=limit)

        return self.compare_suites(base_suites, target_suites)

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
