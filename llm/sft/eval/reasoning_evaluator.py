"""
Generative Multi-Step Mathematical Reasoning Evaluator (GSM8K).

Evaluates free-form chain-of-thought mathematical solutions by extracting
the final numeric prediction via a strict extraction hierarchy (no arbitrary trailing numbers).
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
    category: str = "arithmetic"


DEFAULT_MATH_TASKS: List[MathTask] = [
    MathTask(
        question_id="gsm8k_0",
        question="Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
        ground_truth_solution="Natalia sold 48 / 2 = 24 clips in May. Total = 48 + 24 = 72. #### 72",
        target_answer="72",
        category="arithmetic",
    ),
    MathTask(
        question_id="gsm8k_1",
        question="Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn in dollars?",
        ground_truth_solution="Weng earns 12 / 60 = 0.2 dollars per minute. For 50 minutes, 0.2 * 50 = 10. #### 10",
        target_answer="10",
        category="rates",
    ),
    MathTask(
        question_id="gsm8k_2",
        question="Betty picked 16 apples from the orchard. She gave 4 apples to her neighbor and used half of the remaining apples to bake a pie. How many apples does Betty have left?",
        ground_truth_solution="After neighbor: 16 - 4 = 12. Pie uses 12 / 2 = 6. Remaining = 6. #### 6",
        target_answer="6",
        category="multi_step",
    ),
    MathTask(
        question_id="gsm8k_3",
        question="A store sells notebooks for $3 each and pens for $1.50 each. If Marcus buys 4 notebooks and 6 pens, and pays with a $50 bill, how much change does he receive?",
        ground_truth_solution="Notebooks: 4 * 3 = 12. Pens: 6 * 1.50 = 9. Total = 21. Change = 50 - 21 = 29. #### 29",
        target_answer="29",
        category="finance",
    ),
    MathTask(
        question_id="gsm8k_4",
        question="A train travels at 60 miles per hour for 2.5 hours, and then travels at 80 miles per hour for 1.5 hours. What is the total distance traveled by the train in miles?",
        ground_truth_solution="Distance 1: 60 * 2.5 = 150. Distance 2: 80 * 1.5 = 120. Total = 150 + 120 = 270. #### 270",
        target_answer="270",
        category="rates",
    ),
    MathTask(
        question_id="ng_commerce_vat_1",
        question="A Lagos merchant sells 4 items at 2,500 Naira each. Nigerian VAT of 7.5% is added to the subtotal. What is the final total in Naira?",
        ground_truth_solution="Subtotal = 4 * 2500 = 10000. VAT = 10000 * 0.075 = 750. Total = 10000 + 750 = 10750. #### 10750",
        target_answer="10750",
        category="nigeria_finance",
    ),
    MathTask(
        question_id="ng_commerce_settlement_2",
        question="A customer pays 50,000 Naira for an order. The payment gateway deducts a 1.5% transaction fee plus a 100 Naira flat fee. How much in Naira does the merchant receive?",
        ground_truth_solution="Percent fee = 50000 * 0.015 = 750. Total fees = 750 + 100 = 850. Net = 50000 - 850 = 49150. #### 49150",
        target_answer="49150",
        category="nigeria_finance",
    ),
    MathTask(
        question_id="ng_commerce_kobo_3",
        question="An invoice due is 125,000 Naira. A customer's NIP receipt shows 12,000,000 kobo paid. What is the remaining unpaid balance in Naira?",
        ground_truth_solution="Paid in Naira = 12000000 / 100 = 120000. Remaining = 125000 - 120000 = 5000. #### 5000",
        target_answer="5000",
        category="nigeria_finance",
    ),
]


class ReasoningEvaluator:
    """
    Evaluates step-by-step reasoning and numeric accuracy on mathematical word problems
    using a strict hierarchical answer parser.
    """

    @staticmethod
    def extract_numeric_answer(text: str) -> Optional[str]:
        """
        Extract numeric answer from generated text using strict hierarchy:
        1. Standard GSM8K delimiter '#### <num>'
        2. Structured marker 'The answer is: <num>' / 'Answer: <num>'
        3. LaTeX boxed marker '\\boxed{<num>}'
        Strictly rejects arbitrary trailing numbers to avoid false positives.
        """
        # 1. Standard GSM8K delimiter '#### 42'
        m = re.search(r"####\s*([-\d\.,]+)", text)
        if m:
            clean = m.group(1).replace(",", "").strip().rstrip(".")
            return clean

        # 2. 'The answer is: 42' or 'Answer: 42'
        m = re.search(r"(?:the\s+final\s+answer\s+is|the\s+answer\s+is|final\s+answer:|answer:)\s*[:\$]?\s*([-\d\.,]+)", text, re.IGNORECASE)
        if m:
            clean = m.group(1).replace(",", "").strip().rstrip(".")
            return clean

        # 3. LaTeX boxed formula \boxed{42}
        m = re.search(r"\\boxed\{\s*([-\d\.,]+)\s*\}", text)
        if m:
            clean = m.group(1).replace(",", "").strip().rstrip(".")
            return clean

        return None

    @staticmethod
    def is_answer_equivalent(pred: Optional[str], target: str) -> bool:
        """Check if predicted answer matches target within small float tolerance."""
        if pred is None:
            return False

        clean_target = target.replace(",", "").strip()
        clean_pred = pred.replace(",", "").strip()

        if clean_pred == clean_target:
            return True

        try:
            return abs(float(clean_pred) - float(clean_target)) < 1e-4
        except Exception:
            return False

    def evaluate_task(
        self,
        task: MathTask,
        generate_fn: Callable[[List[Dict[str, str]]], str],
    ) -> Dict[str, Any]:
        """Evaluate a single reasoning problem."""
        prompt = f"{task.question}\nSolve this step by step. End your response with '#### <final_answer>'."
        messages = [{"role": "user", "content": prompt}]
        response = generate_fn(messages)

        pred_answer = self.extract_numeric_answer(response)
        is_correct = self.is_answer_equivalent(pred_answer, task.target_answer)

        # Check if chain-of-thought was present (at least 2 explanatory sentences)
        has_reasoning = len(response.splitlines()) >= 2 or len(response.split()) > 20

        return {
            "question_id": task.question_id,
            "category": task.category,
            "target": task.target_answer,
            "predicted": pred_answer,
            "correct": is_correct,
            "has_reasoning_trace": has_reasoning,
            "response_snippet": response[:160],
        }

    def evaluate_suite(
        self,
        tasks: Optional[List[MathTask]] = None,
        generate_fn: Optional[Callable[[List[Dict[str, str]]], str]] = None,
        limit: Optional[int] = None,
    ) -> SuiteResult:
        """Run complete mathematical reasoning benchmark."""
        bench_tasks = tasks or DEFAULT_MATH_TASKS
        if limit:
            bench_tasks = bench_tasks[:limit]

        total = len(bench_tasks)
        correct_count = 0
        reasoning_trace_count = 0
        failures = []

        for task in bench_tasks:
            res = self.evaluate_task(task, generate_fn)
            if res["correct"]:
                correct_count += 1
            else:
                failures.append(res)
            if res["has_reasoning_trace"]:
                reasoning_trace_count += 1

        accuracy_pct = (correct_count / max(1, total)) * 100.0
        cot_rate_pct = (reasoning_trace_count / max(1, total)) * 100.0

        return SuiteResult(
            suite_name="reasoning",
            total_evaluated=total,
            passed_count=correct_count,
            score_pct=round(accuracy_pct, 2),
            metrics={
                "accuracy_pct": round(accuracy_pct, 2),
                "reasoning_trace_rate_pct": round(cot_rate_pct, 2),
            },
            failures=failures,
        )
