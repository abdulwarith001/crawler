"""
Curriculum scheduler for Stage 4 Verifiable Reasoning RL.
Supports strategies: fixed, linear, adaptive, success_based.
"""

from typing import Any, Dict, List, Optional
from .base import Problem


class CurriculumScheduler:
    """
    Manages problem progression and difficulty adjustment based on model learning progress.
    """

    def __init__(
        self,
        strategy: str = "adaptive",
        current_level: int = 1,
        max_level: int = 3,
        success_threshold: float = 0.75,
        window_size: int = 10,
        linear_step_interval: int = 50,
    ) -> None:
        self.strategy = strategy.lower()
        self.current_level = current_level
        self.max_level = max_level
        self.success_threshold = success_threshold
        self.window_size = window_size
        self.linear_step_interval = linear_step_interval
        
        self.history: List[bool] = []
        self.total_problems_seen = 0

    def record_outcome(self, passed: bool) -> None:
        self.history.append(passed)
        if len(self.history) > self.window_size:
            self.history.pop(0)
        self.total_problems_seen += 1

        if self.strategy in ("adaptive", "success_based"):
            if len(self.history) >= self.window_size:
                success_rate = sum(self.history) / len(self.history)
                if success_rate >= self.success_threshold and self.current_level < self.max_level:
                    self.current_level += 1
                    self.history.clear()
        elif self.strategy == "linear":
            target_level = min(self.max_level, 1 + (self.total_problems_seen // self.linear_step_interval))
            self.current_level = target_level

    def get_current_level(self) -> int:
        return self.current_level

    def should_include_problem(self, problem: Problem) -> bool:
        if self.strategy == "fixed":
            return True
        return problem.level <= self.current_level

    def state_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "current_level": self.current_level,
            "max_level": self.max_level,
            "success_threshold": self.success_threshold,
            "window_size": self.window_size,
            "linear_step_interval": self.linear_step_interval,
            "history": list(self.history),
            "total_problems_seen": self.total_problems_seen,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.strategy = state.get("strategy", self.strategy)
        self.current_level = state.get("current_level", self.current_level)
        self.max_level = state.get("max_level", self.max_level)
        self.success_threshold = state.get("success_threshold", self.success_threshold)
        self.window_size = state.get("window_size", self.window_size)
        self.linear_step_interval = state.get("linear_step_interval", self.linear_step_interval)
        self.history = list(state.get("history", []))
        self.total_problems_seen = state.get("total_problems_seen", 0)
