"""
Coding problem verifier executing solutions against unit tests in sandbox.
"""

import ast
import re
from typing import Any, Dict, List, Optional
from .base import Verifier, VerificationResult
from .sandbox import SandboxExecutor
from ..problems.base import Problem


class CodingVerifier(Verifier):
    """
    Deterministic verifier for coding tasks.
    """

    def __init__(
        self,
        sandbox: Optional[SandboxExecutor] = None,
        timeout_seconds: float = 3.0,
        memory_limit_mb: int = 512,
        network_enabled: bool = False,
    ) -> None:
        self.sandbox = sandbox or SandboxExecutor(
            timeout_seconds=timeout_seconds,
            memory_limit_mb=memory_limit_mb,
            network_enabled=network_enabled,
        )

    @classmethod
    def extract_code(cls, response: str) -> str:
        """
        Extracts code from <solution> tag, markdown blocks, triple quotes, or function definitions.
        """
        if not response:
            return ""

        # 1. Check <solution>...</solution>
        sol_match = re.search(r"<solution>(.*?)</solution>", response, re.DOTALL | re.IGNORECASE)
        candidate = sol_match.group(1).strip() if sol_match else response

        # 2. Check ```python ... ```
        block_match = re.findall(r"```(?:python|py|javascript|js|typescript|ts)?\s*(.*?)\s*```", candidate, re.DOTALL | re.IGNORECASE)
        if block_match:
            return block_match[-1].strip()

        # 3. Check '''python ... ''' or """python ... """
        triple_quotes = re.findall(r"(?:'''|\"\"\")(?:python|py)?\s*(.*?)\s*(?:'''|\"\"\")", candidate, re.DOTALL | re.IGNORECASE)
        if triple_quotes:
            return triple_quotes[-1].strip()

        # 4. Check if python function 'def ' exists in candidate
        if "def " in candidate:
            def_idx = candidate.find("def ")
            func_code = candidate[def_idx:].strip()
            for end_marker in ["'''", '"""', "</solution>", "<eos>", "<|endoftext|>"]:
                if end_marker in func_code:
                    func_code = func_code.split(end_marker)[0].strip()
            return func_code

        return candidate.strip()

    def verify(self, problem: Problem, response: str) -> VerificationResult:
        code = self.extract_code(response)
        if not code:
            return VerificationResult(
                passed=False,
                reward=0.0,
                feedback="Error: No code found in <solution> tag or markdown code block.",
                test_results={"status": "EMPTY_CODE"},
            )

        lang = problem.metadata.get("language", "python").lower()
        if lang == "python":
            try:
                ast.parse(code)
            except SyntaxError as e:
                return VerificationResult(
                    passed=False,
                    reward=0.0,
                    feedback=f"SyntaxError at line {e.lineno}: {e.msg}",
                    test_results={"status": "SYNTAX_ERROR", "lineno": e.lineno, "msg": e.msg},
                )

        test_code = problem.metadata.get("test_code") or problem.verifier_config.get("test_code")
        if not test_code:
            # Check for tests list in metadata
            tests = problem.metadata.get("tests", [])
            entry_point = problem.metadata.get("entry_point", "")
            if tests and entry_point:
                test_lines = ["if __name__ == '__main__':"]
                for t_idx, t in enumerate(tests):
                    inp = t.get("input")
                    exp = t.get("output")
                    test_lines.append(f"    got = {entry_point}(*{inp!r}) if isinstance({inp!r}, list) else {entry_point}({inp!r})")
                    test_lines.append(f"    assert got == {exp!r}, f'Test case {t_idx + 1} failed: for input {inp!r}, expected {exp!r}, but got {{got!r}}'")
                test_code = "\n".join(test_lines)

        if not test_code:
            return VerificationResult(
                passed=False,
                reward=0.0,
                feedback="Configuration error: No test harness provided for coding verification.",
                test_results={"status": "NO_TESTS"},
            )

        timeout = problem.verifier_config.get("timeout_seconds", self.sandbox.timeout_seconds)
        exec_out = self.sandbox.execute(code=code, language=lang, timeout=timeout, test_harness=test_code)

        # Calculate optional reasoning format bonus
        format_bonus = 0.0
        if "<think>" in response and "</think>" in response:
            think_content = response.split("<think>")[1].split("</think>")[0].strip()
            if len(think_content) > 10:
                format_bonus = 0.05

        if exec_out.status == "PASSED":
            return VerificationResult(
                passed=True,
                reward=min(1.0, 1.0 + format_bonus),
                feedback="All tests passed successfully.",
                test_results={"status": "PASSED", "duration_sec": exec_out.duration_sec, "format_bonus": format_bonus},
            )
        elif exec_out.status == "TIMEOUT":
            return VerificationResult(
                passed=False,
                reward=0.10,
                feedback=f"TimeLimitExceeded: Solution exceeded timeout limit of {timeout}s (valid syntax verified).",
                test_results={"status": "TIMEOUT", "duration_sec": exec_out.duration_sec},
            )
        elif exec_out.status == "MEMORY_EXCEEDED":
            return VerificationResult(
                passed=False,
                reward=0.10,
                feedback="MemoryLimitExceeded: Solution exceeded allowed memory quota (valid syntax verified).",
                test_results={"status": "MEMORY_EXCEEDED"},
            )
        else:
            # Graded partial credit:
            # 0.30 if code executed and failed assertion (logic error but valid function definition and execution)
            # 0.15 if code raised runtime exception (NameError, TypeError, etc.)
            err_line = exec_out.error_message or "AssertionError"
            is_assertion = "assertionerror" in (exec_out.stderr or "").lower() or "assertion" in err_line.lower()
            base_reward = 0.30 if is_assertion else 0.15

            return VerificationResult(
                passed=False,
                reward=round(base_reward + format_bonus, 3),
                feedback=f"Execution failed: {err_line}",
                test_results={"status": exec_out.status, "stderr": exec_out.stderr, "returncode": exec_out.returncode, "is_assertion": is_assertion},
            )
