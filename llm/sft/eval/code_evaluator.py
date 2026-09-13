"""
Generative Code Execution Evaluator (Pass@1 with Subprocess Sandbox & Granular Diagnostics).

Evaluates Python code generation by extracting code blocks and executing them
against unit tests inside an isolated sandbox with resource bounds.
"""

from dataclasses import dataclass, field
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional
from llm.sft.eval.models import SandboxConfig, SuiteResult


@dataclass
class CodingTask:
    task_id: str
    prompt: str
    entry_point: str
    test_code: str
    benchmark: str = "humaneval"
    category: str = "algorithms"


DEFAULT_CODING_TASKS: List[CodingTask] = [
    CodingTask(
        task_id="humaneval_0",
        prompt="def has_close_elements(numbers: list[float], threshold: float) -> bool:\n    \"\"\"Check if in given list of numbers, are any two numbers closer to each other than given threshold.\"\"\"",
        entry_point="has_close_elements",
        test_code="assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0], 0.3) == True\nassert has_close_elements([1.0, 2.0, 3.0], 0.1) == False\nassert has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0], 0.3) == True",
        category="arrays",
    ),
    CodingTask(
        task_id="humaneval_1",
        prompt="def separate_paren_groups(paren_string: str) -> list[str]:\n    \"\"\"Input to this function is a string containing multiple groups of nested parentheses. Separate those groups into separate strings and return the list.\"\"\"",
        entry_point="separate_paren_groups",
        test_code="assert separate_paren_groups('( ) (( )) (( )( ))') == ['()', '(())', '(()())']\nassert separate_paren_groups('()') == ['()']",
        category="strings",
    ),
    CodingTask(
        task_id="humaneval_2",
        prompt="def truncate_number(number: float) -> float:\n    \"\"\"Given a positive floating point number, it can be decomposed into integer part and decimals. Return the decimal part.\"\"\"",
        entry_point="truncate_number",
        test_code="assert abs(truncate_number(3.5) - 0.5) < 1e-6\nassert abs(truncate_number(1.33) - 0.33) < 1e-6",
        category="math",
    ),
    CodingTask(
        task_id="humaneval_3",
        prompt="def below_zero(operations: list[int]) -> bool:\n    \"\"\"You're given a list of deposit and withdrawal operations on a bank account that starts with zero balance. Detect if balance falls below zero at any point.\"\"\"",
        entry_point="below_zero",
        test_code="assert below_zero([1, 2, 3]) == False\nassert below_zero([1, 2, -4, 5]) == True\nassert below_zero([1, -1, 2, -2, -1]) == True",
        category="algorithms",
    ),
    CodingTask(
        task_id="humaneval_4",
        prompt="def mean_absolute_deviation(numbers: list[float]) -> float:\n    \"\"\"Calculate Mean Absolute Deviation around the mean of a list of numbers.\"\"\"",
        entry_point="mean_absolute_deviation",
        test_code="assert abs(mean_absolute_deviation([1.0, 2.0, 3.0, 4.0]) - 1.0) < 1e-6",
        category="math",
    ),
]


class CodeEvaluator:
    """
    Evaluates generated Python solutions against unit test assertions with granular failure classification.
    """

    def __init__(self, sandbox_cfg: Optional[SandboxConfig] = None) -> None:
        self.sandbox_cfg = sandbox_cfg or SandboxConfig()

    @staticmethod
    def extract_code(text: str, entry_point: Optional[str] = None) -> Optional[str]:
        """Extract Python function code from markdown fences or raw code."""
        fences = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
        if fences:
            if entry_point:
                for f in fences:
                    if f"def {entry_point}" in f:
                        return f.strip()
            return fences[0].strip()

        lines = text.splitlines()
        code_lines = []
        in_func = False
        for line in lines:
            if line.strip().startswith("def ") or line.strip().startswith("import ") or line.strip().startswith("from "):
                in_func = True
            if in_func:
                code_lines.append(line)
        if code_lines:
            return "\n".join(code_lines).strip()

        return None

    def execute_in_sandbox(self, full_script: str) -> Dict[str, Any]:
        """Execute a Python script string in a timeout-bounded subprocess."""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(full_script)
            temp_path = tf.name

        try:
            cmd = [sys.executable, temp_path]
            p = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.sandbox_cfg.timeout_seconds,
            )
            if p.returncode == 0:
                return {"status": "success", "error_type": None, "detail": ""}
            else:
                err = p.stderr.strip()
                if "SyntaxError" in err:
                    return {"status": "failure", "error_type": "syntax_failure", "detail": err.splitlines()[-1]}
                elif "AssertionError" in err:
                    return {"status": "failure", "error_type": "wrong_answer", "detail": "AssertionError"}
                elif "MemoryError" in err:
                    return {"status": "failure", "error_type": "sandbox_violation", "detail": "MemoryError"}
                else:
                    last_line = err.splitlines()[-1] if err.splitlines() else "Non-zero exit"
                    return {"status": "failure", "error_type": "runtime_failure", "detail": last_line}
        except subprocess.TimeoutExpired:
            return {"status": "failure", "error_type": "timeout", "detail": f"Exceeded {self.sandbox_cfg.timeout_seconds}s limit"}
        except Exception as ex:
            return {"status": "failure", "error_type": "runtime_failure", "detail": str(ex)}
        finally:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass

    def evaluate_task(
        self,
        task: CodingTask,
        generate_fn: Callable[[List[Dict[str, str]]], str],
    ) -> Dict[str, Any]:
        """Evaluate a single coding benchmark task."""
        messages = [
            {"role": "user", "content": f"Complete the following Python function:\n```python\n{task.prompt}\n```"}
        ]
        raw_output = generate_fn(messages)
        code = self.extract_code(raw_output, entry_point=task.entry_point)

        if not code or task.entry_point not in code:
            return {
                "task_id": task.task_id,
                "passed": False,
                "error_type": "generation_failure",
                "detail": "Failed to extract function definition",
            }

        # Build execution test harness
        test_script = f"{code}\n\n{task.test_code}\n"
        exec_res = self.execute_in_sandbox(test_script)

        return {
            "task_id": task.task_id,
            "category": task.category,
            "passed": exec_res["status"] == "success",
            "error_type": exec_res["error_type"],
            "detail": exec_res["detail"],
            "code_snippet": code[:140],
        }

    def evaluate_suite(
        self,
        tasks: Optional[List[CodingTask]] = None,
        generate_fn: Optional[Callable[[List[Dict[str, str]]], str]] = None,
        limit: Optional[int] = None,
    ) -> SuiteResult:
        """Run complete sandboxed code execution benchmark."""
        bench_tasks = tasks or DEFAULT_CODING_TASKS
        if limit:
            bench_tasks = bench_tasks[:limit]

        total = len(bench_tasks)
        passed = 0
        error_breakdown: Dict[str, int] = {
            "generation_failure": 0,
            "syntax_failure": 0,
            "runtime_failure": 0,
            "wrong_answer": 0,
            "timeout": 0,
            "sandbox_violation": 0,
        }
        failures = []

        for task in bench_tasks:
            res = self.evaluate_task(task, generate_fn)
            if res["passed"]:
                passed += 1
            else:
                err = res.get("error_type", "runtime_failure")
                if err in error_breakdown:
                    error_breakdown[err] += 1
                failures.append(res)

        score_pct = (passed / max(1, total)) * 100.0

        return SuiteResult(
            suite_name="code",
            total_evaluated=total,
            passed_count=passed,
            score_pct=round(score_pct, 2),
            metrics={
                "pass_at_1_pct": round(score_pct, 2),
                "error_breakdown": error_breakdown,
            },
            failures=failures,
        )
