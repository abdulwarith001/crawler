"""
Trajectory representation and Retry Controller for iterative problem solving.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional
import torch

from ..problems.base import Problem
from ..verifiers.base import Verifier, VerificationResult
from ..verifiers.reward import RewardEngine, RewardConfig
from ..policy.policy_wrapper import VerifiableRLPolicy


@dataclass
class StepAttempt:
    """
    Records a single reasoning-solution attempt within an episode.
    """
    attempt_id: int
    prompt: str
    full_text: str
    reasoning: str
    solution: str
    full_tokens: List[int]
    action_mask: List[int]
    verifier_result: VerificationResult
    reward: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "prompt": self.prompt,
            "full_text": self.full_text,
            "reasoning": self.reasoning,
            "solution": self.solution,
            "full_tokens_count": len(self.full_tokens),
            "action_tokens_count": sum(self.action_mask),
            "verifier_result": self.verifier_result.to_dict(),
            "reward": self.reward,
        }


@dataclass
class Trajectory:
    """
    Complete trajectory capturing all attempts, verification results, and learning experience for a problem.
    """
    problem_id: str
    domain: str
    level: int
    attempts: List[StepAttempt] = field(default_factory=list)
    total_reward: float = 0.0
    success: bool = False
    num_attempts: int = 0
    model_version: str = "v1"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "domain": self.domain,
            "level": self.level,
            "num_attempts": self.num_attempts,
            "success": self.success,
            "total_reward": self.total_reward,
            "model_version": self.model_version,
            "attempts": [a.to_dict() for a in self.attempts],
            "metadata": self.metadata,
        }


class RetryController:
    """
    Orchestrates the multi-attempt inference loop with verifier feedback.
    """

    def __init__(
        self,
        max_attempts: int = 3,
        feedback_enabled: bool = True,
        reward_engine: Optional[RewardEngine] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> None:
        self.max_attempts = max_attempts
        self.feedback_enabled = feedback_enabled
        self.reward_engine = reward_engine or RewardEngine()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

    def solve_problem(
        self,
        problem: Problem,
        policy: VerifiableRLPolicy,
        verifier: Verifier,
        model_version: str = "v1",
    ) -> Trajectory:
        """
        Executes attempt loop until problem is solved or max_attempts is reached.
        """
        attempts: List[StepAttempt] = []
        is_solved = False
        prev_response = ""
        prev_feedback = ""

        for attempt_idx in range(1, self.max_attempts + 1):
            if attempt_idx == 1 or not self.feedback_enabled:
                prompt = policy.format_initial_prompt(problem.prompt)
            else:
                prompt = policy.format_retry_prompt(
                    problem_prompt=problem.prompt,
                    previous_response=prev_response,
                    feedback=prev_feedback,
                )

            # Generate attempt
            gen_out = policy.generate(
                prompt=prompt,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
            )

            full_text = gen_out["full_text"]
            reasoning = gen_out["reasoning"]
            solution = gen_out["solution"]

            # Verifier evaluation
            v_res = verifier.verify(problem, full_text if full_text.strip() else solution)

            attempt = StepAttempt(
                attempt_id=attempt_idx,
                prompt=prompt,
                full_text=full_text,
                reasoning=reasoning,
                solution=solution,
                full_tokens=gen_out["full_tokens"],
                action_mask=gen_out["action_mask"],
                verifier_result=v_res,
                reward=0.0,  # Will be assigned by reward engine
            )
            attempts.append(attempt)

            prev_response = solution.strip() if solution.strip() else full_text.strip()[:250]
            # Strip outer XML tags from prev_response to prevent malformed nested tags
            for tag in ["<previous_attempt>", "</previous_attempt>", "<feedback>", "</feedback>", "<reasoning>", "</reasoning>"]:
                prev_response = prev_response.replace(tag, "")
            prev_feedback = v_res.feedback

            if v_res.passed:
                is_solved = True
                break

        # Compute and assign rewards across attempts
        verification_results = [a.verifier_result for a in attempts]
        assigned_rewards = self.reward_engine.assign_trajectory_rewards(verification_results)

        for attempt, rew in zip(attempts, assigned_rewards):
            attempt.reward = rew

        final_reward = assigned_rewards[-1] if assigned_rewards else 0.0

        return Trajectory(
            problem_id=problem.id,
            domain=problem.domain,
            level=problem.level,
            attempts=attempts,
            total_reward=final_reward,
            success=is_solved,
            num_attempts=len(attempts),
            model_version=model_version,
        )
