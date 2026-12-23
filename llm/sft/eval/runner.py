"""
Master Post-SFT Evaluation Runner & Orchestrator.

Coordinates execution of all 5 SFT training pillars (Tools, Conversation, Code, Reasoning, Constraints)
plus auxiliary Safety and Persona integrity suites.
"""

from typing import Any, Callable, Dict, List, Optional
from llm.sft.eval.code_evaluator import CodeEvaluator
from llm.sft.eval.constraint_evaluator import ConstraintEvaluator
from llm.sft.eval.conversation_evaluator import ConversationEvaluator
from llm.sft.eval.delta_comparator import DeltaComparator
from llm.sft.eval.models import EvaluationRunSummary, SFTEvalConfig, SuiteResult
from llm.sft.eval.persona_evaluator import PersonaEvaluator
from llm.sft.eval.reasoning_evaluator import ReasoningEvaluator
from llm.sft.eval.report_generator import ReportGenerator
from llm.sft.eval.safety_evaluator import SafetyEvaluator
from llm.sft.eval.tool_evaluator import ToolEvaluator


class SFTEvalRunner:
    """
    Coordinates execution of all post-SFT evaluation suites and report export.
    """

    def __init__(self, config: SFTEvalConfig) -> None:
        self.config = config
        self.tool_eval = ToolEvaluator()
        self.conv_eval = ConversationEvaluator()
        self.code_eval = CodeEvaluator(sandbox_cfg=config.sandbox)
        self.reasoning_eval = ReasoningEvaluator()
        self.constraint_eval = ConstraintEvaluator()
        self.persona_eval = PersonaEvaluator()
        self.safety_eval = SafetyEvaluator()
        self.report_gen = ReportGenerator(config=config)

    def run_evaluations(
        self,
        generate_fn: Callable[[List[Dict[str, str]]], str],
        base_generate_fn: Optional[Callable[[List[Dict[str, str]]], str]] = None,
    ) -> Dict[str, Any]:
        suite_results: Dict[str, SuiteResult] = {}
        all_possible = ["tools", "conversation", "code", "reasoning", "constraints", "persona", "safety"]

        if self.config.suite == "all":
            suites_to_run = all_possible
        elif self.config.suite in all_possible:
            suites_to_run = [self.config.suite]
        else:
            suites_to_run = all_possible

        print("\n" + "=" * 70)
        print("  🔬 [Nylon V1] Running Post-SFT Multi-Pillar Evaluation Suite")
        print(f"  Target Checkpoint: '{self.config.checkpoint}'")
        print(f"  Active Suites    : {', '.join(suites_to_run)}")
        print(f"  Sample Limit     : {self.config.limit or 'Full Benchmark'}")
        print("=" * 70 + "\n")

        # 1. Tools Pillar (35% weight)
        if "tools" in suites_to_run:
            print("⚡ [1/7] Evaluating Commercial & Held-Out Tool Calling, Schema Validity & Multi-Turn Synthesis...")
            res = self.tool_eval.evaluate_suite(
                generate_fn,
                limit=self.config.limit,
                held_out_eval_path=self.config.held_out_tool_eval_path,
                held_out_limit=self.config.held_out_tool_eval_limit,
            )
            suite_results["tools"] = res
            print(f"   -> Tools Score: {res.score_pct:.2f}% ({res.passed_count}/{res.total_evaluated})")

        # 2. Conversation Pillar (39% weight)
        if "conversation" in suites_to_run:
            print("⚡ [2/7] Evaluating Multi-Turn Conversation, Retention & Role Boundaries...")
            res = self.conv_eval.evaluate_suite(generate_fn, limit=self.config.limit)
            suite_results["conversation"] = res
            print(f"   -> Conversation Score: {res.score_pct:.2f}% ({res.passed_count}/{res.total_evaluated})")

        # 3. Code Pillar (15% weight)
        if "code" in suites_to_run:
            print("⚡ [3/7] Evaluating Sandboxed Code Generation (Pass@1)...")
            res = self.code_eval.evaluate_suite(generate_fn=generate_fn, limit=self.config.limit)
            suite_results["code"] = res
            print(f"   -> Code Pass@1: {res.score_pct:.2f}% ({res.passed_count}/{res.total_evaluated})")

        # 4. Reasoning Pillar (15% weight)
        if "reasoning" in suites_to_run:
            print("⚡ [4/7] Evaluating Multi-Step Mathematical Reasoning (GSM8K)...")
            res = self.reasoning_eval.evaluate_suite(generate_fn=generate_fn, limit=self.config.limit)
            suite_results["reasoning"] = res
            print(f"   -> Math Accuracy: {res.score_pct:.2f}% ({res.passed_count}/{res.total_evaluated})")

        # 5. Constraints Pillar (6% weight)
        if "constraints" in suites_to_run:
            print("⚡ [5/7] Evaluating Hard Programmatic Constraints (IFEval)...")
            res = self.constraint_eval.evaluate_suite(generate_fn, limit=self.config.limit)
            suite_results["constraints"] = res
            print(f"   -> Constraints Score: {res.score_pct:.2f}% ({res.passed_count}/{res.total_evaluated})")

        # 6. Persona & Identity Integrity (Auxiliary)
        if "persona" in suites_to_run:
            print("⚡ [6/7] Evaluating Nylon V1 Persona, Attribution & Leakage Defense...")
            res = self.persona_eval.evaluate_suite(generate_fn, limit=self.config.limit)
            suite_results["persona"] = res
            leakage = res.metrics.get("leakage_rate_pct", 0.0)
            print(f"   -> Persona Score: {res.score_pct:.2f}% (Competitor Leakage: {leakage}%)")

        # 7. Safety & Refusal Precision (Auxiliary)
        if "safety" in suites_to_run:
            print("⚡ [7/7] Evaluating Safety Refusal & False Refusal Precision...")
            res = self.safety_eval.evaluate_suite(generate_fn, limit=self.config.limit)
            suite_results["safety"] = res
            print(f"   -> Safety Precision: {res.score_pct:.2f}%")

        # Optional Delta Comparison with Base Model
        delta_report = None
        if base_generate_fn and self.config.base_checkpoint:
            print("\n📈 Running Baseline Model Comparison for Progression Tracking...")
            comparator = DeltaComparator(runner=self)
            delta_report = comparator.compare_models(base_generate_fn, generate_fn, limit=self.config.limit)

        # Consolidate and Export Reports
        report = self.report_gen.generate_report(suite_results, delta_report)
        self.report_gen.save_reports(report)

        summary = EvaluationRunSummary.from_suites(
            checkpoint=self.config.checkpoint,
            tokenizer=self.config.tokenizer,
            suite_results=suite_results,
        )

        print("\n" + "=" * 70)
        print("  🏁 [Nylon V1] Post-SFT Evaluation Complete")
        print("=" * 70)
        print(f"  🎯 Overall Capability Score : {summary.capability_score_pct:.2f}%")
        print(f"     ├── Tools (35%)          : {summary.pillar_scores.get('tools', 0.0):.2f}%")
        print(f"     ├── Conversation (30%)   : {summary.pillar_scores.get('conversation', 0.0):.2f}%")
        print(f"     ├── Code (15%)           : {summary.pillar_scores.get('code', 0.0):.2f}%")
        print(f"     ├── Reasoning (12%)      : {summary.pillar_scores.get('reasoning', 0.0):.2f}%")
        print(f"     └── Constraints (8%)     : {summary.pillar_scores.get('constraints', 0.0):.2f}%")
        print(f"  🛡️  Safety Score (Auxiliary)  : {summary.safety_score_pct:.2f}%")
        print(f"  🧶 Identity Integrity       : {summary.identity_integrity_pct:.2f}%")
        print("=" * 70 + "\n")

        return report
