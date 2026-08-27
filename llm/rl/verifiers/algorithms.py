"""
Algorithm problem verifier with hidden test suites, runtime limits, and partial scoring.
"""

import ast
import json
import time
from typing import Any, Dict, List, Optional
from .base import Verifier, VerificationResult
from .coding import CodingVerifier
from .sandbox import SandboxExecutor
from ..problems.base import Problem


class AlgorithmVerifier(Verifier):
    """
    Verifier for algorithmic problems with hidden unit test batches and partial reward scoring.
    """

    def __init__(
        self,
        sandbox: Optional[SandboxExecutor] = None,
        timeout_seconds: float = 4.0,
        memory_limit_mb: int = 512,
    ) -> None:
        self.sandbox = sandbox or SandboxExecutor(
            timeout_seconds=timeout_seconds,
            memory_limit_mb=memory_limit_mb,
        )

    def verify(self, problem: Problem, response: str) -> VerificationResult:
        code = CodingVerifier.extract_code(response)
        if not code:
            return VerificationResult(
                passed=False,
                reward=0.0,
                feedback="Error: No code found in <solution> tag.",
                test_results={"status": "EMPTY_CODE"},
            )

        try:
            ast.parse(code)
        except SyntaxError as e:
            return VerificationResult(
                passed=False,
                reward=0.0,
                feedback=f"SyntaxError at line {e.lineno}: {e.msg}",
                test_results={"status": "SYNTAX_ERROR", "lineno": e.lineno, "msg": e.msg},
            )

        # Retrieve hidden test suite
        tests = problem.metadata.get("hidden_tests") or problem.verifier_config.get("hidden_tests") or problem.metadata.get("tests", [])
        entry_point = problem.metadata.get("entry_point") or problem.verifier_config.get("entry_point", "solution")

        if not tests:
            # Fallback to test_code if provided
            test_code = problem.metadata.get("test_code") or problem.verifier_config.get("test_code")
            if test_code:
                exec_out = self.sandbox.execute(code=code, test_harness=test_code)
                passed = exec_out.status == "PASSED"
                return VerificationResult(
                    passed=passed,
                    reward=1.0 if passed else 0.0,
                    feedback="All tests passed." if passed else f"Test failure: {exec_out.error_message}",
                    test_results={"status": exec_out.status, "duration_sec": exec_out.duration_sec},
                )
            return VerificationResult(
                passed=False,
                reward=0.0,
                feedback="Configuration error: No test cases found for algorithm verifier.",
                test_results={"status": "NO_TESTS"},
            )

        # Build dynamic multi-test runner
        test_runner_script = [
            "import json, sys",
            "results = {'passed': 0, 'total': 0, 'failed_index': -1, 'error': None}",
            "tests_data = " + repr(tests),
            f"entry_fn = globals().get('{entry_point}')",
            "if entry_fn is None:",
            f"    results['error'] = 'EntryPointNotFound: function {entry_point} not defined'",
            "else:",
            "    results['total'] = len(tests_data)",
            "    for i, t in enumerate(tests_data):",
            "        inp = t.get('input', [])",
            "        exp = t.get('output')",
            "        try:",
            "            if isinstance(inp, list):",
            "                got = entry_fn(*inp)",
            "            elif isinstance(inp, dict):",
            "                got = entry_fn(**inp)",
            "            else:",
            "                got = entry_fn(inp)",
            "            if got == exp:",
            "                results['passed'] += 1",
            "            else:",
            "                if results['failed_index'] == -1:",
            "                    results['failed_index'] = i",
            "                    results['error'] = f'Test {i+1} failed: for input {inp!r}, expected {exp!r}, but got {got!r}'",
            "        except Exception as e:",
            "            if results['failed_index'] == -1:",
            "                results['failed_index'] = i",
            "                results['error'] = f'{type(e).__name__} on test {i+1}: {str(e)}'",
            "print('---VRRL_JSON_START---')",
            "print(json.dumps(results))",
            "print('---VRRL_JSON_END---')",
        ]

        harness = "\n".join(test_runner_script)
        timeout = float(problem.verifier_config.get("timeout_seconds", self.sandbox.timeout_seconds))
        exec_out = self.sandbox.execute(code=code, timeout=timeout, test_harness=harness)

        if exec_out.status == "TIMEOUT":
            return VerificationResult(
                passed=False,
                reward=0.0,
                feedback=f"TimeLimitExceeded: Algorithm exceeded timeout of {timeout}s on hidden tests.",
                test_results={"status": "TIMEOUT"},
            )

        # Parse test results JSON
        total_tests = len(tests)
        passed_tests = 0
        failure_reason = exec_out.error_message or "Execution failed"

        if "---VRRL_JSON_START---" in exec_out.stdout:
            try:
                json_part = exec_out.stdout.split("---VRRL_JSON_START---")[1].split("---VRRL_JSON_END---")[0].strip()
                res_dict = json.loads(json_part)
                passed_tests = res_dict.get("passed", 0)
                total_tests = res_dict.get("total", total_tests)
                if res_dict.get("error"):
                    failure_reason = res_dict["error"]
            except Exception:
                pass

        all_passed = (passed_tests == total_tests) and (total_tests > 0)
        
        # Calculate partial score
        if total_tests > 0:
            fraction = passed_tests / total_tests
        else:
            fraction = 0.0

        full_bonus = float(problem.verifier_config.get("success_bonus", 0.0))
        reward = fraction + (full_bonus if all_passed else 0.0)
        reward = min(1.0, max(0.0, reward))

        if all_passed:
            feedback = f"All {total_tests} hidden tests passed."
        else:
            feedback = f"Tests: {passed_tests}/{total_tests} passed. Failure info: {failure_reason}."

        return VerificationResult(
            passed=all_passed,
            reward=reward,
            feedback=feedback,
            test_results={
                "passed_tests": passed_tests,
                "total_tests": total_tests,
                "duration_sec": exec_out.duration_sec,
                "status": "PASSED" if all_passed else "FAILED",
            },
        )
