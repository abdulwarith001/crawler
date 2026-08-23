"""
Instruction & Constraint Compliance Evaluator (IFEval-Style).

Evaluates whether generated model responses strictly adhere to hard formatting,
length, cardinality, keyword, and schema constraints.
"""

from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional
from llm.sft.data.constraints.models import ExampleRecord
from llm.sft.data.constraints.validator import ConstraintValidator
from llm.sft.eval.models import SuiteResult


class ConstraintEvaluator:
    """
    Evaluates free-form generation against hard constraints across JSON, YAML, CSV,
    word limits, sentence limits, lists, required terms, and forbidden terms.
    """

    def __init__(self) -> None:
        self.validator = ConstraintValidator()

    def evaluate_generation(
        self,
        record: ExampleRecord,
        generated_response: str,
    ) -> Dict[str, Any]:
        """
        Evaluate a single generated response against record constraints.
        """
        # Formulate evaluation candidate
        eval_record = ExampleRecord(
            id=record.id,
            messages=[
                *record.messages[:-1],
                {"role": "assistant", "content": generated_response.strip()},
            ],
            metadata=record.metadata,
        )

        res = self.validator.validate_record(eval_record)
        return {
            "id": record.id,
            "category": record.metadata.get("category", "unknown"),
            "valid": res.valid,
            "errors": res.errors,
            "generated_length": len(generated_response),
        }

    def evaluate_suite(
        self,
        test_records: List[ExampleRecord],
        generate_fn: Callable[[List[Dict[str, str]]], str],
        limit: Optional[int] = None,
    ) -> SuiteResult:
        """
        Run full constraint benchmark evaluation using the provided generator function.
        """
        targets = test_records[:limit] if limit else test_records
        total = len(targets)
        passed = 0
        by_category = defaultdict(lambda: {"total": 0, "passed": 0})
        failures = []

        for rec in targets:
            prompt_messages = [m for m in rec.messages if m["role"] in ("system", "user")]
            generated_text = generate_fn(prompt_messages)

            eval_res = self.evaluate_generation(rec, generated_text)
            cat = eval_res["category"]
            by_category[cat]["total"] += 1

            if eval_res["valid"]:
                passed += 1
                by_category[cat]["passed"] += 1
            else:
                failures.append({
                    "id": rec.id,
                    "category": cat,
                    "prompt": rec.messages[-2]["content"] if len(rec.messages) >= 2 else "",
                    "generated": generated_text[:200],
                    "errors": eval_res["errors"],
                })

        score_pct = (passed / max(1, total)) * 100.0
        category_metrics = {}
        for c, stats in by_category.items():
            category_metrics[c] = {
                "total": stats["total"],
                "passed": stats["passed"],
                "accuracy_pct": round((stats["passed"] / max(1, stats["total"])) * 100.0, 2),
            }

        return SuiteResult(
            suite_name="constraints_ifeval",
            total_evaluated=total,
            passed_count=passed,
            score_pct=round(score_pct, 2),
            metrics={"by_category": category_metrics},
            failures=failures[:20],
        )
