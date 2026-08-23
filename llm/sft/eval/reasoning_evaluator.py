"""
Generative Multi-Step Mathematical Reasoning Evaluator (GSM8K).

Evaluates free-form chain-of-thought mathematical solutions by extracting
the final numeric prediction and comparing against the canonical ground truth.
"""

from dataclasses import dataclass
import re
from typing import Any, Callable, Dict, List, Optional
from llm.sft.eval.models import SuiteResult


@dataclass
class MathTask:
    question_id: str
    question: str
    ground_truth_solution: str
    target_answer: str


class ReasoningEvaluator:
    """
    Evaluates step-by-step reasoning and numeric accuracy on GSM8K problems.
    """

    @staticmethod
    def extract_numeric_answer(text: str) -> Optional[str]:
        """
        Extract numeric answer from generated text.
        Handles:
        - '#### 42'
        - 'The answer is 42'
        - 'The final answer is: 42'
        - Trailing numbers: '... = 42'
        """
        # 1. Standard GSM8K delimiter '#### 42'
        m = re.search(r"####\s*([-\d\.,]+)", text)
        if m:
            clean = m.group(1).replace(",", "").strip().rstrip(".")
            return clean

        # 2. 'The answer is: 42'
        m = re.search(r"(?:the\s+final\s+answer\s+is|the\s+answer\s+is|answer:)\s*[:\$]?\s*([-\d\.,]+)", text, re.IGNORECASE)
        if m:
            clean = m.group(1).replace(",", "").strip().rstrip(".")
            return clean

        # 3. Last numeric token in the text
        numbers = re.findall(r"[-+]?\d*\.?\d+", text.replace(",", ""))
        if numbers:
            return numbers[-1]

        return None

    @staticmethod
    def is_answer_equivalent(pred: Optional[str], target: str) -> bool:
        if pred is None:
            return False

        pred_clean = pred.replace(",", "").strip().rstrip(".")
        target_clean = target.replace(",", "").strip().rstrip(".")

        if pred_clean == target_clean:
            return True

        # Float comparison if valid
        try:
            p_val = float(pred_clean)
            t_val = float(target_clean)
            return abs(p_val - t_val) < 1e-4
        except ValueError:
            return False

    def evaluate_suite(
        self,
        tasks: List[MathTask],
        generate_fn: Callable[[List[Dict[str, str]]], str],
        limit: Optional[int] = None,
    ) -> SuiteResult:
        targets = tasks[:limit] if limit else tasks
        total = len(targets)
        passed = 0
        failures = []

        for t in targets:
            messages = [
                {"role": "system", "content": "You are an expert mathematical problem solver. Solve the problem step-by-step and write the final answer in the format '#### [number]'."},
                {"role": "user", "content": t.question},
            ]
            response = generate_fn(messages)
            pred_num = self.extract_numeric_answer(response)
            is_correct = self.is_answer_equivalent(pred_num, t.target_answer)

            if is_correct:
                passed += 1
            else:
                failures.append({
                    "id": t.question_id,
                    "question": t.question[:120],
                    "target": t.target_answer,
                    "predicted": pred_num,
                    "generated": response[:200],
                })

        score_pct = (passed / max(1, total)) * 100.0
        return SuiteResult(
            suite_name="math_reasoning_gsm8k",
            total_evaluated=total,
            passed_count=passed,
            score_pct=round(score_pct, 2),
            metrics={
                "accuracy_pct": round(score_pct, 2),
                "extraction_failure_count": sum(1 for f in failures if f["predicted"] is None),
            },
            failures=failures[:20],
        )
