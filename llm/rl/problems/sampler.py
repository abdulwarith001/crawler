"""
Problem samplers supporting uniform, domain-balanced, difficulty-balanced, and curriculum-aware sampling.
"""

import random
from typing import Dict, List, Optional
from .base import Problem
from .curriculum import CurriculumScheduler
from .dataset import RLProblemDataset


class ProblemSampler:
    """
    Samples problems from a dataset according to configured strategy.
    """

    def __init__(
        self,
        dataset: RLProblemDataset,
        strategy: str = "domain_balanced",
        domain_weights: Optional[Dict[str, float]] = None,
        curriculum: Optional[CurriculumScheduler] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.dataset = dataset
        self.strategy = strategy.lower()
        self.domain_weights = domain_weights or {"mathematics": 0.34, "coding": 0.33, "algorithms": 0.33}
        self.curriculum = curriculum
        self.rng = random.Random(seed)

    def sample(self) -> Problem:
        candidates = list(self.dataset.problems)
        if self.curriculum:
            filtered = [p for p in candidates if self.curriculum.should_include_problem(p)]
            if filtered:
                candidates = filtered

        if not candidates:
            candidates = list(self.dataset.problems)

        if self.strategy == "uniform":
            return self.rng.choice(candidates)

        elif self.strategy == "domain_balanced":
            # Group by domain
            by_domain: Dict[str, List[Problem]] = {}
            for p in candidates:
                by_domain.setdefault(p.domain.lower(), []).append(p)

            available_domains = [d for d in by_domain if by_domain[d]]
            if not available_domains:
                return self.rng.choice(candidates)

            # Normalize weights for available domains
            weights = [self.domain_weights.get(d, 1.0) for d in available_domains]
            chosen_domain = self.rng.choices(available_domains, weights=weights, k=1)[0]
            return self.rng.choice(by_domain[chosen_domain])

        elif self.strategy == "difficulty_balanced":
            by_level: Dict[int, List[Problem]] = {}
            for p in candidates:
                by_level.setdefault(p.level, []).append(p)
            available_levels = sorted(list(by_level.keys()))
            chosen_level = self.rng.choice(available_levels)
            return self.rng.choice(by_level[chosen_level])

        return self.rng.choice(candidates)
