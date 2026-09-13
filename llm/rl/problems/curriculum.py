"""
Curriculum scheduler for Stage 4 Verifiable Reasoning RL.
Supports strategies: fixed, linear, adaptive, success_based.
"""

from typing import Any, Dict, List, Optional
from .base import Problem


class CurriculumScheduler:
    """
    Manages problem progression and difficulty adjustment based on model learning progress.
    Supports independent per-domain progression so that mastery in one domain (e.g. math)
    does not prematurely advance unrelated domains (e.g. coding or tools).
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
        self.initial_level = current_level
        self.current_level = current_level
        self.max_level = max_level
        self.success_threshold = success_threshold
        self.window_size = window_size
        self.linear_step_interval = linear_step_interval

        self.history: List[bool] = []
        self.total_problems_seen = 0

        # Per-domain curriculum tracking
        self.domain_levels: Dict[str, int] = {}
        self.domain_histories: Dict[str, List[bool]] = {}
        self.domain_seen: Dict[str, int] = {}

    def record_outcome(self, passed: bool, domain: Optional[str] = None) -> None:
        """Records problem outcome, updating both global and per-domain difficulty levels."""
        self.history.append(passed)
        if len(self.history) > self.window_size:
            self.history.pop(0)
        self.total_problems_seen += 1

        # 1. Update Global Level
        if self.strategy in ("adaptive", "success_based"):
            if len(self.history) >= self.window_size:
                success_rate = sum(self.history) / len(self.history)
                if success_rate >= self.success_threshold and self.current_level < self.max_level:
                    self.current_level += 1
                    self.history.clear()
        elif self.strategy == "linear":
            target_level = min(self.max_level, 1 + (self.total_problems_seen // self.linear_step_interval))
            self.current_level = target_level

        # 2. Update Per-Domain Level independently
        if domain:
            dom = domain.lower().strip()
            if dom not in self.domain_levels:
                self.domain_levels[dom] = self.initial_level
            if dom not in self.domain_histories:
                self.domain_histories[dom] = []
            if dom not in self.domain_seen:
                self.domain_seen[dom] = 0

            self.domain_histories[dom].append(passed)
            if len(self.domain_histories[dom]) > self.window_size:
                self.domain_histories[dom].pop(0)
            self.domain_seen[dom] += 1

            if self.strategy in ("adaptive", "success_based"):
                if len(self.domain_histories[dom]) >= self.window_size:
                    dom_rate = sum(self.domain_histories[dom]) / len(self.domain_histories[dom])
                    if dom_rate >= self.success_threshold and self.domain_levels[dom] < self.max_level:
                        self.domain_levels[dom] += 1
                        self.domain_histories[dom].clear()
            elif self.strategy == "linear":
                dom_target = min(self.max_level, 1 + (self.domain_seen[dom] // self.linear_step_interval))
                self.domain_levels[dom] = dom_target

    def get_current_level(self, domain: Optional[str] = None) -> int:
        """Returns the current difficulty level, optionally scoped to a specific domain."""
        if domain:
            dom = domain.lower().strip()
            return self.domain_levels.get(dom, self.initial_level)
        return self.current_level

    def should_include_problem(self, problem: Problem) -> bool:
        """Filters problems by current difficulty level for the problem's domain."""
        if self.strategy == "fixed":
            return True
        curr_lvl = self.get_current_level(problem.domain)
        return problem.level <= curr_lvl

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
            "domain_levels": dict(self.domain_levels),
            "domain_histories": {k: list(v) for k, v in self.domain_histories.items()},
            "domain_seen": dict(self.domain_seen),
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
        self.domain_levels = dict(state.get("domain_levels", {}))
        self.domain_histories = {k: list(v) for k, v in state.get("domain_histories", {}).items()}
        self.domain_seen = dict(state.get("domain_seen", {}))
