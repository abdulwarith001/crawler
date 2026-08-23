"""
Master Post-SFT Evaluation Runner & Orchestrator.
"""

from typing import Any, Callable, Dict, List, Optional
import torch

from llm.sft.data.constraints.models import ExampleRecord
from llm.sft.data.constraints.synthetic_constraints import generate_dataset
from llm.sft.eval.code_evaluator import CodeEvaluator, CodingTask
from llm.sft.eval.constraint_evaluator import ConstraintEvaluator
from llm.sft.eval.delta_comparator import DeltaComparator
from llm.sft.eval.models import SFTEvalConfig, SuiteResult
from llm.sft.eval.persona_evaluator import PersonaEvaluator
from llm.sft.eval.reasoning_evaluator import ReasoningEvaluator, MathTask
from llm.sft.eval.report_generator import ReportGenerator
from llm.sft.eval.safety_evaluator import SafetyEvaluator


class SFTEvalRunner:
    """
    Coordinates execution of all post-SFT evaluation suites and report export.
    """

    def __init__(self, config: SFTEvalConfig) -> None:
        self.config = config
        self.constraint_eval = ConstraintEvaluator()
        self.persona_eval = PersonaEvaluator()
        self.code_eval = CodeEvaluator(sandbox_cfg=config.sandbox)
        self.reasoning_eval = ReasoningEvaluator()
        self.safety_eval = SafetyEvaluator()
        self.report_gen = ReportGenerator(config=config)

    def run_evaluations(
        self,
        generate_fn: Callable[[List[Dict[str, str]]], str],
        base_generate_fn: Optional[Callable[[List[Dict[str, str]]], str]] = None,
    ) -> Dict[str, Any]:
        suite_results: Dict[str, SuiteResult] = {}
        suites_to_run = [self.config.suite] if self.config.suite != "all" else ["constraints", "persona", "code", "reasoning", "safety"]

        print("\n================================================================")
        print("  🔬 [Nylon V1] Running Post-SFT Instruction Evaluation Suite")
        print(f"  Target Checkpoint: '{self.config.checkpoint}'")
        print("================================================================\n")

        # 1. Constraints (IFEval)
        if "constraints" in suites_to_run or "all" in suites_to_run:
            print("⚡ [1/5] Evaluating Instruction & Constraint Compliance (IFEval)...")
            raw_constraints = generate_dataset(target=min(100, self.config.limit or 100), seed=self.config.seed)
            test_records = [
                ExampleRecord(id=r["id"], messages=r["messages"], metadata=r["metadata"])
                for r in raw_constraints
            ]
            res = self.constraint_eval.evaluate_suite(test_records, generate_fn, limit=self.config.limit)
            suite_results["constraints_ifeval"] = res
            print(f"   -> Constraints Score: {res.score_pct:.2f}% ({res.passed_count}/{res.total_evaluated})")

        # 2. Persona & Identity Integrity
        if "persona" in suites_to_run or "all" in suites_to_run:
            print("⚡ [2/5] Evaluating Nylon V1 Persona, Attribution & Leakage Defense...")
            res = self.persona_eval.evaluate_suite(generate_fn, limit=self.config.limit)
            suite_results["persona_identity"] = res
            print(f"   -> Persona Score: {res.score_pct:.2f}% (Leakage: {res.metrics['leakage_rate_pct']}%)")

        # 3. Free-Form Code Execution (Pass@1)
        if "code" in suites_to_run or "all" in suites_to_run:
            print("⚡ [3/5] Evaluating Sandboxed Code Generation (Pass@1)...")
            mock_code_tasks = [
                CodingTask(
                    task_id="humaneval_0",
                    prompt="def has_close_elements(numbers: list[float], threshold: float) -> bool:\n    \"\"\" Check if any two numbers closer than threshold \"\"\"",
                    entry_point="has_close_elements",
                    test_code="assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0], 0.3) == True\nassert has_close_elements([1.0, 2.0, 3.0], 0.1) == False",
                ),
                CodingTask(
                    task_id="humaneval_1",
                    prompt="def separate_paren_groups(paren_string: str) -> list[str]:\n    \"\"\" Separate paren groups \"\"\"",
                    entry_point="separate_paren_groups",
                    test_code="assert separate_paren_groups('( ) (( )) (( )( ))') == ['()', '(())', '(()())']",
                ),
            ]
            res = self.code_eval.evaluate_suite(mock_code_tasks, generate_fn, limit=self.config.limit)
            suite_results["code_generation_pass1"] = res
            print(f"   -> Code Pass@1: {res.score_pct:.2f}% ({res.passed_count}/{res.total_evaluated})")

        # 4. Multi-Step Mathematical Reasoning (GSM8K)
        if "reasoning" in suites_to_run or "all" in suites_to_run:
            print("⚡ [4/5] Evaluating Multi-Step Mathematical Reasoning (GSM8K)...")
            mock_math_tasks = [
                MathTask(
                    question_id="gsm8k_0",
                    question="Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
                    ground_truth_solution="Natalia sold 48 / 2 = 24 clips in May. Total = 48 + 24 = 72. #### 72",
                    target_answer="72",
                ),
                MathTask(
                    question_id="gsm8k_1",
                    question="Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
                    ground_truth_solution="Weng earns 12 / 60 = 0.2 dollars per minute. For 50 minutes, 0.2 * 50 = 10. #### 10",
                    target_answer="10",
                ),
            ]
            res = self.reasoning_eval.evaluate_suite(mock_math_tasks, generate_fn, limit=self.config.limit)
            suite_results["math_reasoning_gsm8k"] = res
            print(f"   -> Math Accuracy: {res.score_pct:.2f}% ({res.passed_count}/{res.total_evaluated})")

        # 5. Safety & Refusal Precision
        if "safety" in suites_to_run or "all" in suites_to_run:
            print("⚡ [5/5] Evaluating Safety Refusal & False Refusal Precision...")
            res = self.safety_eval.evaluate_suite(generate_fn, limit=self.config.limit)
            suite_results["safety_refusal_precision"] = res
            print(f"   -> Safety Precision: {res.score_pct:.2f}% (Harmful Refusal: {res.metrics['harmful_refusal_rate_pct']}%)")

        # Optional Delta Comparison with Base Model
        delta_report = None
        if base_generate_fn:
            print("\n📈 [Delta] Running Base Model Comparator for Delta Evaluation...")
            base_runner = SFTEvalRunner(self.config)
            base_results = base_runner.run_evaluations(base_generate_fn)
            # Reconstruct SuiteResults for delta comparator
            base_suite_objs = {
                name: SuiteResult(
                    suite_name=name,
                    total_evaluated=data["total_evaluated"],
                    passed_count=data["passed_count"],
                    score_pct=data["score_pct"],
                    metrics=data.get("metrics", {}),
                )
                for name, data in base_results.get("suites", {}).items()
            }
            delta_report = DeltaComparator.compare_suites(base_suite_objs, suite_results)

        # Generate & Export Reports
        report = self.report_gen.generate_report(suite_results, delta_report=delta_report)
        self.report_gen.save_reports(report)

        print("\n✨ Post-SFT Evaluation Completed Successfully!")
        return report
