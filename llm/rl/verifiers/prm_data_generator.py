"""
Synthetic Perturbation Data Generator for Process Reward Model (PRM) Supervision.

Generates ground-truth step-level labels without human annotation:
1. Takes verified solutions that pass automated unit tests.
2. Segments solutions into discrete derivation/code steps.
3. Injects subtle controlled semantic mutations (operator inversions, off-by-one, boundary flips).
4. Verifies the mutated program in the sandboxed verifier.
5. If the tests break, precisely labels unperturbed steps as +1.0 and the faulty step as -1.0.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple

from ..problems.base import Problem
from .base import Verifier, VerificationResult


@dataclass
class PRMStep:
    """
    A single reasoning or code step with step-level validity supervision.
    """
    step_index: int
    step_text: str
    label: float  # +1.0 for valid deduction/step, -1.0 for invalid/buggy step
    is_perturbed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "step_text": self.step_text,
            "label": self.label,
            "is_perturbed": self.is_perturbed,
        }


@dataclass
class PRMTrajectory:
    """
    Complete trajectory with step-level PRM annotations.
    """
    problem_id: str
    steps: List[PRMStep] = field(default_factory=list)
    terminal_passed: bool = False
    full_code: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "terminal_passed": self.terminal_passed,
            "steps": [s.to_dict() for s in self.steps],
            "full_code": self.full_code,
        }


class PRMPerturbationEngine:
    """
    Generates verified step-level training pairs via synthetic perturbation.
    """

    OPERATOR_MUTATIONS = [
        (r"\s\+\s", " - "),
        (r"\s-\s", " + "),
        (r"\s\*\s", " // "),
        (r"\s//\s", " * "),
        (r"==", "!="),
        (r"!=", "=="),
        (r"<=", ">"),
        (r">=", "<"),
        (r"\band\b", "or"),
        (r"\bor\b", "and"),
        (r"\bTrue\b", "False"),
        (r"\bFalse\b", "True"),
        (r"\+\s*1\b", "- 1"),
        (r"-\s*1\b", "+ 1"),
    ]

    def segment_into_steps(self, code_or_text: str) -> List[str]:
        """
        Segment a code snippet or thought chain into discrete logical steps.
        Preserves non-empty lines and indentation structure.
        """
        lines = [line for line in code_or_text.splitlines() if line.strip()]
        if not lines:
            return [code_or_text.strip()] if code_or_text.strip() else []
        return lines

    def perturb_step(self, step_text: str) -> Tuple[str, bool]:
        """
        Apply a single controlled mutation to a step.
        
        Returns:
            Tuple of (mutated_step_text, was_mutated_boolean).
        """
        for pattern, replacement in self.OPERATOR_MUTATIONS:
            if re.search(pattern, step_text):
                mutated = re.sub(pattern, replacement, step_text, count=1)
                if mutated != step_text:
                    return mutated, True
        return step_text, False

    def generate_training_pair(
        self,
        problem: Problem,
        verified_code: str,
        verifier: Verifier,
    ) -> Tuple[PRMTrajectory, Optional[PRMTrajectory]]:
        """
        Generate a positive (all +1.0) and negative (fault-localized -1.0) PRM pair.
        
        Args:
            problem: Target Problem with unit tests / assertions.
            verified_code: Python code known to pass all unit tests.
            verifier: Sandboxed Verifier.
            
        Returns:
            Tuple of (positive_trajectory, optional_negative_trajectory).
        """
        steps = self.segment_into_steps(verified_code)
        if not steps:
            raise ValueError("Provided code produced 0 steps.")

        # 1. Positive Trajectory: All original steps are valid (+1.0)
        positive_steps = [
            PRMStep(step_index=i, step_text=step, label=1.0, is_perturbed=False)
            for i, step in enumerate(steps)
        ]
        pos_trajectory = PRMTrajectory(
            problem_id=problem.id,
            steps=positive_steps,
            terminal_passed=True,
            full_code=verified_code,
        )

        # 2. Try perturbing each step from middle to end to find an intermediate error
        neg_trajectory: Optional[PRMTrajectory] = None

        # Candidate step indices to perturb (ignore first line if it is just 'def foo():')
        candidate_indices = [
            i for i in range(len(steps))
            if not steps[i].strip().startswith("def ")
        ]

        for step_idx in candidate_indices:
            orig_step = steps[step_idx]
            mutated_step, was_mutated = self.perturb_step(orig_step)
            if not was_mutated:
                continue

            # Reassemble code with the single mutated step
            mutated_steps = list(steps)
            mutated_steps[step_idx] = mutated_step
            mutated_code = "\n".join(mutated_steps)

            # Test the mutated code in the sandbox verifier
            res = verifier.verify(problem, mutated_code)
            if not res.passed:
                # Successfully created a broken solution with known fault location!
                labeled_steps = []
                for i, s_text in enumerate(mutated_steps):
                    if i < step_idx:
                        # Prior steps were sound
                        labeled_steps.append(PRMStep(step_index=i, step_text=s_text, label=1.0, is_perturbed=False))
                    elif i == step_idx:
                        # The faulty step that introduced the bug
                        labeled_steps.append(PRMStep(step_index=i, step_text=s_text, label=-1.0, is_perturbed=True))
                    else:
                        # Downstream steps following the error
                        labeled_steps.append(PRMStep(step_index=i, step_text=s_text, label=-1.0, is_perturbed=False))

                neg_trajectory = PRMTrajectory(
                    problem_id=problem.id,
                    steps=labeled_steps,
                    terminal_passed=False,
                    full_code=mutated_code,
                )
                break  # Found our negative example

        return pos_trajectory, neg_trajectory
