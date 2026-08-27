"""
Verifier base interface and result data structures.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from ..problems.base import Problem


@dataclass
class VerificationResult:
    """
    Standardized result returned by all deterministic verifiers.
    """
    passed: bool
    reward: float
    feedback: str
    test_results: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "reward": self.reward,
            "feedback": self.feedback,
            "test_results": self.test_results,
            "metadata": self.metadata,
        }


class Verifier(ABC):
    """
    Abstract verifier interface.
    """

    @abstractmethod
    def verify(self, problem: Problem, response: str) -> VerificationResult:
        """
        Verifies model response against problem constraints deterministically.
        """
        pass
