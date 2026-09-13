"""
Mathematics problem verifier supporting numerical, fractional, and symbolic equivalence.
"""

from fractions import Fraction
import math
import re
from typing import Any, Dict, Optional, Tuple, Union
from .base import Verifier, VerificationResult
from ..problems.base import Problem

try:
    import sympy
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False


class MathVerifier(Verifier):
    """
    Deterministic mathematics verifier using exact equality, numerical tolerance, and SymPy symbolic equivalence.
    """

    def __init__(self, default_tolerance: float = 1e-5) -> None:
        self.default_tolerance = default_tolerance

    @classmethod
    def extract_answer(cls, response: str) -> Optional[str]:
        """
        Extracts mathematical answer from <solution> tag or standard formats.
        """
        if not response:
            return None

        # 1. Check <solution>...</solution>
        sol_match = re.search(r"<solution>(.*?)</solution>", response, re.DOTALL | re.IGNORECASE)
        if sol_match:
            candidate = sol_match.group(1).strip()
            # If candidate contains \boxed{}, extract inner
            boxed = re.findall(r"\\boxed\{([^{}]+)\}", candidate)
            if boxed:
                return boxed[-1].strip()
            # If candidate contains #### <num>, extract inner
            hash_in_sol = re.findall(r"####\s*([-\w\./\+=\*]+)", candidate)
            if hash_in_sol:
                return hash_in_sol[-1].strip()
            # If candidate has multiple lines, take the last non-empty line
            lines = [l.strip() for l in candidate.splitlines() if l.strip()]
            if lines:
                last_line = lines[-1]
                if "####" in last_line:
                    return last_line.split("####")[-1].strip()
                return last_line
            return candidate

        # 2. Check \boxed{...}
        boxed = re.findall(r"\\boxed\{([^{}]+)\}", response)
        if boxed:
            return boxed[-1].strip()

        # 3. Check GSM8K #### <num>
        hash_match = re.findall(r"####\s*([-\w\./\+=\*]+)", response)
        if hash_match:
            return hash_match[-1].strip()

        # 4. Check 'answer is ...' or '= ...'
        eq_match = re.findall(r"(?:the answer is|answer is|is|=)\s*([-\d\w\./\+\*\^ -]+)", response, re.IGNORECASE)
        if eq_match:
            return eq_match[-1].strip().rstrip(".")

        # 5. Check last line of solution text
        lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
        if lines:
            return lines[-1]

        return None

    def _compare_symbolic(self, pred_str: str, exp_str: str) -> bool:
        if not HAS_SYMPY:
            return pred_str.replace(" ", "") == exp_str.replace(" ", "")

        transformations = standard_transformations + (implicit_multiplication_application,)
        try:
            p_expr = parse_expr(pred_str, transformations=transformations)
            e_expr = parse_expr(exp_str, transformations=transformations)
            diff = sympy.simplify(p_expr - e_expr)
            return diff == 0
        except Exception:
            return False

    def _compare_numerical(self, pred_str: str, exp_str: str, tol: float) -> bool:
        try:
            # Handle fractions like '3/4'
            p_val = float(Fraction(pred_str))
            e_val = float(Fraction(exp_str))
            return abs(p_val - e_val) <= tol or math.isclose(p_val, e_val, rel_tol=tol, abs_tol=tol)
        except Exception:
            try:
                p_val = float(pred_str.replace(",", ""))
                e_val = float(exp_str.replace(",", ""))
                return abs(p_val - e_val) <= tol or math.isclose(p_val, e_val, rel_tol=tol, abs_tol=tol)
            except Exception:
                return False

    def verify(self, problem: Problem, response: str) -> VerificationResult:
        extracted = self.extract_answer(response)
        if not extracted:
            return VerificationResult(
                passed=False,
                reward=0.0,
                feedback="Error: No mathematical answer found in <solution> tag or reasoning.",
                test_results={"extracted": None},
            )

        expected = str(problem.metadata.get("ground_truth") or problem.verifier_config.get("expected_answer") or "").strip()
        if not expected:
            return VerificationResult(
                passed=False,
                reward=0.0,
                feedback="Configuration error: No ground truth answer specified for math problem.",
                test_results={"status": "NO_GROUND_TRUTH"},
            )

        tolerance = float(problem.verifier_config.get("tolerance", self.default_tolerance))
        mode = problem.verifier_config.get("mode", "auto")

        # 1. Exact string match
        if extracted.lower().replace(" ", "") == expected.lower().replace(" ", ""):
            return VerificationResult(
                passed=True,
                reward=1.0,
                feedback="Answer matches expected ground truth exactly.",
                test_results={"extracted": extracted, "expected": expected, "match_type": "exact"},
            )

        # 2. Numerical comparison
        if mode in ("auto", "numeric"):
            if self._compare_numerical(extracted, expected, tolerance):
                return VerificationResult(
                    passed=True,
                    reward=1.0,
                    feedback="Answer matches within numerical tolerance.",
                    test_results={"extracted": extracted, "expected": expected, "match_type": "numerical"},
                )

        # 3. Symbolic comparison
        if mode in ("auto", "symbolic"):
            if self._compare_symbolic(extracted, expected):
                return VerificationResult(
                    passed=True,
                    reward=1.0,
                    feedback="Answer is algebraically equivalent to expected ground truth.",
                    test_results={"extracted": extracted, "expected": expected, "match_type": "symbolic"},
                )

        return VerificationResult(
            passed=False,
            reward=0.0,
            feedback=f"Incorrect answer. Submitted: '{extracted}'. Verification failed against problem constraints.",
            test_results={"extracted": extracted, "status": "INCORRECT"},
        )
