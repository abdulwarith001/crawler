"""
Generative Code Execution Evaluator (Pass@1 with Subprocess Sandbox).

Evaluates free-form code generation benchmarks (HumanEval & MBPP) by extracting Python
code blocks and executing them against unit tests inside an isolated sandbox.
"""

from dataclasses import dataclass
import os
import re
import subprocess
import sys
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


class CodeEvaluator:
    """
    Evaluates generated Python solutions against unit test assertions.
    """

    def __init__(self, sandbox_cfg: Optional[SandboxConfig] = None) -> None:
        self.sandbox_cfg = sandbox_cfg or SandboxConfig()

    @staticmethod
    def extract_code(text: str, entry_point: Optional[str] = None) -> str:
        """
        Extract Python function code from markdown fences or raw code.
        """
        fences = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
        if fences:
            # Pick fence containing entry point if multiple exist
            if entry_point:
                for f in fences:
                    if f"def {entry_point}" in f or entry_point in f:
                        return f.strip()
            return fences[0].strip()

        # If no fences, strip markdown chatter and return code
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

        return text.strip()

    def run_sandbox_test(self, generated_code: str, test_code: str) -> Dict[str, Any]:
        """
        Executes code + test in isolated child subprocess with timeout.
        """
        full_code = f"{generated_code}\n\n{test_code}\n"
        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": "",
            "LANG": "en_US.UTF-8",
        }

        try:
            res = subprocess.run(
                [sys.executable, "-c", full_code],
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=self.sandbox_cfg.timeout_seconds,
            )
            if res.returncode == 0:
                return {"status": "PASSED", "error": None}
            else:
                err_msg = (res.stderr or res.stdout or "Execution failed").strip()
                if "AssertionError" in err_msg:
                    status = "ASSERTION_FAILED"
                elif "SyntaxError" in err_msg:
                    status = "SYNTAX_ERROR"
                else:
                    status = "RUNTIME_ERROR"
                return {"status": status, "error": err_msg.splitlines()[-1] if err_msg else "Error"}
        except subprocess.TimeoutExpired:
            return {"status": "TIMEOUT", "error": f"Execution exceeded {self.sandbox_cfg.timeout_seconds}s timeout"}
        except Exception as e:
            return {"status": "RUNTIME_ERROR", "error": str(e)}

    def evaluate_suite(
        self,
        tasks: List[CodingTask],
        generate_fn: Callable[[List[Dict[str, str]]], str],
        limit: Optional[int] = None,
    ) -> SuiteResult:
        targets = tasks[:limit] if limit else tasks
        total = len(targets)
        passed = 0
        failures = []

        for t in targets:
            messages = [
                {"role": "system", "content": "You are an expert Python programming assistant. Provide only the complete, correct Python code implementation."},
                {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{t.prompt}\n```"},
            ]
            raw_gen = generate_fn(messages)
            code = self.extract_code(raw_gen, entry_point=t.entry_point)
            res = self.run_sandbox_test(code, t.test_code)

            if res["status"] == "PASSED":
                passed += 1
            else:
                failures.append({
                    "task_id": t.task_id,
                    "status": res["status"],
                    "error": res["error"],
                    "extracted_code": code[:200],
                })

        score_pct = (passed / max(1, total)) * 100.0
        return SuiteResult(
            suite_name="code_generation_pass1",
            total_evaluated=total,
            passed_count=passed,
            score_pct=round(score_pct, 2),
            metrics={
                "pass_at_1_pct": round(score_pct, 2),
                "timeouts": sum(1 for f in failures if f["status"] == "TIMEOUT"),
                "syntax_errors": sum(1 for f in failures if f["status"] == "SYNTAX_ERROR"),
            },
            failures=failures[:20],
        )
