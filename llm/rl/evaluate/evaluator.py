"""
Scientific evaluation suite for Stage 4 Verifiable Reasoning RL.
Evaluates held-out benchmark performance, retry progression, transfer, and learning efficiency.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer
from ..problems.base import Problem
from ..problems.dataset import RLProblemDataset
from ..verifiers.base import Verifier
from ..verifiers.coding import CodingVerifier
from ..verifiers.math import MathVerifier
from ..verifiers.algorithms import AlgorithmVerifier
from ..verifiers.tools import ToolCallingVerifier
from ..verifiers.constraints import ConstraintVerifier
from ..policy.policy_wrapper import VerifiableRLPolicy
from ..trajectory.trajectory import Trajectory, RetryController


@dataclass
class EvaluationMetrics:
    total_problems: int
    pass_at_1: float
    eventual_pass: float
    average_attempts: float
    domain_accuracies: Dict[str, float] = field(default_factory=dict)
    level_accuracies: Dict[int, float] = field(default_factory=dict)
    attempt_success_distribution: Dict[int, float] = field(default_factory=dict)
    details: List[Dict[str, Any]] = field(default_factory=list)


class VRRLEvaluator:
    """
    Scientific evaluator executing evaluation under strict torch.no_grad() without weight modification.
    """

    def __init__(
        self,
        policy_model: GPTModel,
        tokenizer: Tokenizer,
        device: Optional[torch.device] = None,
        max_attempts: int = 3,
        temperature: float = 0.0,
        max_new_tokens: int = 512,
    ) -> None:
        self.device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        self.policy_model = policy_model.to(self.device)
        self.tokenizer = tokenizer
        self.max_attempts = max_attempts
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

        self.policy = VerifiableRLPolicy(
            model=self.policy_model,
            tokenizer=self.tokenizer,
            device=self.device,
        )

        self.verifiers: Dict[str, Verifier] = {
            "mathematics": MathVerifier(),
            "coding": CodingVerifier(),
            "algorithms": AlgorithmVerifier(),
            "tools": ToolCallingVerifier(),
            "constraints": ConstraintVerifier(thought_stripping=True),
            "chat": ConstraintVerifier(thought_stripping=True),
        }

        self.retry_controller = RetryController(
            max_attempts=max_attempts,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )

    def get_verifier(self, domain: str) -> Verifier:
        d = str(domain).lower()
        if d in self.verifiers:
            return self.verifiers[d]
        if "tool" in d:
            return self.verifiers["tools"]
        if "constraint" in d or "ifeval" in d:
            return self.verifiers["constraints"]
        if "math" in d:
            return self.verifiers["mathematics"]
        return self.verifiers["coding"]

    @torch.no_grad()
    def evaluate_dataset(self, dataset: RLProblemDataset) -> EvaluationMetrics:
        """
        Runs comprehensive evaluation over an unseen problem dataset.
        """
        self.policy_model.eval()

        total = len(dataset)
        first_attempt_pass = 0
        eventual_pass = 0
        total_attempts = 0

        domain_totals = defaultdict(int)
        domain_passes = defaultdict(int)
        level_totals = defaultdict(int)
        level_passes = defaultdict(int)
        attempt_counts = defaultdict(int)

        details: List[Dict[str, Any]] = []

        for p_idx, problem in enumerate(dataset):
            verifier = self.get_verifier(problem.domain)
            traj = self.retry_controller.solve_problem(
                problem=problem,
                policy=self.policy,
                verifier=verifier,
                model_version="eval",
            )

            is_first_pass = bool(traj.attempts and traj.attempts[0].verifier_result.passed)
            if is_first_pass:
                first_attempt_pass += 1

            if traj.success:
                eventual_pass += 1
                # Which attempt passed?
                for att in traj.attempts:
                    if att.verifier_result.passed:
                        attempt_counts[att.attempt_id] += 1
                        break

            total_attempts += traj.num_attempts

            domain = problem.domain.lower()
            domain_totals[domain] += 1
            if traj.success:
                domain_passes[domain] += 1

            level = problem.level
            level_totals[level] += 1
            if traj.success:
                level_passes[level] += 1

            status_icon = "✅ PASSED" if traj.success else "❌ FAILED"
            attempts_str = f"({traj.num_attempts} att)"
            print(f"  [{p_idx + 1:02d}/{total:02d}] {problem.id:<18} [{domain.upper()[:4]}-L{level}] -> {status_icon} {attempts_str}")

            details.append({
                "problem_id": problem.id,
                "domain": domain,
                "level": level,
                "first_attempt_passed": is_first_pass,
                "eventual_passed": traj.success,
                "num_attempts": traj.num_attempts,
                "reward": traj.total_reward,
            })

        pass_at_1 = (first_attempt_pass / total) if total > 0 else 0.0
        eventual = (eventual_pass / total) if total > 0 else 0.0
        avg_attempts = (total_attempts / total) if total > 0 else 0.0

        domain_accs = {
            d: (domain_passes[d] / domain_totals[d]) if domain_totals[d] > 0 else 0.0
            for d in domain_totals
        }
        level_accs = {
            l: (level_passes[l] / level_totals[l]) if level_totals[l] > 0 else 0.0
            for l in level_totals
        }
        attempt_dist = {
            k: (attempt_counts[k] / total) if total > 0 else 0.0
            for k in range(1, self.max_attempts + 1)
        }

        return EvaluationMetrics(
            total_problems=total,
            pass_at_1=pass_at_1,
            eventual_pass=eventual,
            average_attempts=avg_attempts,
            domain_accuracies=domain_accs,
            level_accuracies=level_accs,
            attempt_success_distribution=attempt_dist,
            details=details,
        )

    def run_transfer_experiment(
        self,
        problem_a: Problem,
        problem_b: Problem,
        trainer_fn: Any,
    ) -> Dict[str, Any]:
        """
        Tests whether an online RL update on Problem A produces measurable transfer on Problem B:
        Delta P = P(B | theta_{after A}) - P(B | theta_{before A})
        """
        # 1. Evaluate B before A
        verifier_b = self.get_verifier(problem_b.domain)
        traj_b_before = self.retry_controller.solve_problem(problem_b, self.policy, verifier_b)
        rew_b_before = traj_b_before.total_reward

        # 2. Update model on Problem A
        verifier_a = self.get_verifier(problem_a.domain)
        traj_a = self.retry_controller.solve_problem(problem_a, self.policy, verifier_a)
        trainer_fn([traj_a])

        # 3. Evaluate B after A
        traj_b_after = self.retry_controller.solve_problem(problem_b, self.policy, verifier_b)
        rew_b_after = traj_b_after.total_reward

        delta = rew_b_after - rew_b_before

        return {
            "problem_a": problem_a.id,
            "domain_a": problem_a.domain,
            "problem_b": problem_b.id,
            "domain_b": problem_b.domain,
            "b_reward_before": rew_b_before,
            "b_reward_after": rew_b_after,
            "delta": delta,
            "transfer_occurred": delta > 0,
        }
