"""
Test-Time Compute Engine: Verifier-Filtered Best-of-N Trajectory Search.

Implements a two-tiered selection architecture:
- Tier 1: Objective Ground Truth Gate (CodingVerifier / MathVerifier).
- Tier 2: Step-Level PRM Ranking (selects highest-quality reasoning among passing candidates,
  or best-effort logic if none fully pass).
"""

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import torch

from ..problems.base import Problem
from ..trajectory.budget_controller import BudgetConfig, BudgetController, ReasoningResult
from ..verifiers.base import Verifier, VerificationResult
from ..verifiers.prm_model import ProcessRewardModel, StepRewardAggregator


@dataclass
class SearchConfig:
    """
    Configuration options for Best-of-N test-time search.
    
    Attributes:
        num_candidates: Number of reasoning rollouts N to sample per prompt (default: 4).
        temperature: Sampling temperature for candidate diversity (default: 0.7).
        top_p: Nucleus sampling threshold (default: 0.95).
        thinking_budget: Per-candidate deliberation token budget (default: 1024).
        lambda_prm: Weight multiplier for PRM step scores (default: 0.2).
    """
    num_candidates: int = 4
    temperature: float = 0.7
    top_p: float = 0.95
    thinking_budget: int = 1024
    lambda_prm: float = 0.2


@dataclass
class CandidateResult:
    """
    Evaluation result for a single candidate reasoning trajectory.
    """
    candidate_id: int
    raw_text: str
    clean_solution: str
    reasoning_text: str
    reasoning_tokens_used: int
    verifier_result: Optional[VerificationResult] = None
    step_scores: List[float] = field(default_factory=list)
    combined_score: float = 0.0
    passed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "clean_solution": self.clean_solution,
            "reasoning_tokens_used": self.reasoning_tokens_used,
            "passed": self.passed,
            "combined_score": round(self.combined_score, 4),
            "step_scores": [round(s, 4) for s in self.step_scores],
        }


@dataclass
class SearchResult:
    """
    Summary outcome of the Best-of-N search.
    """
    best_candidate: CandidateResult
    all_candidates: List[CandidateResult]
    num_candidates: int
    num_passed: int
    pass_at_k: bool
    selection_reason: str
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "best_candidate": self.best_candidate.to_dict(),
            "all_candidates": [c.to_dict() for c in self.all_candidates],
            "num_candidates": self.num_candidates,
            "num_passed": self.num_passed,
            "pass_at_k": self.pass_at_k,
            "selection_reason": self.selection_reason,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
        }


class BestOfNSampler:
    """
    Orchestrates sampling N reasoning rollouts and selecting the optimal candidate
    using verifier filtering and PRM scoring.
    """

    def __init__(
        self,
        config: Optional[SearchConfig] = None,
        prm: Optional[ProcessRewardModel] = None,
        aggregator: Optional[StepRewardAggregator] = None,
    ) -> None:
        self.config = config or SearchConfig()
        self.prm = prm
        self.aggregator = aggregator or StepRewardAggregator(lambda_prm=self.config.lambda_prm)
        self.budget_controller = BudgetController(BudgetConfig(thinking_budget=self.config.thinking_budget))

    def evaluate_candidate(
        self,
        candidate_id: int,
        raw_text: str,
        problem: Problem,
        verifier: Verifier,
        step_encoder: Optional[Callable[[str], torch.Tensor]] = None,
    ) -> CandidateResult:
        """
        Evaluate a single candidate via budget extraction, verifier testing, and PRM scoring.
        """
        # 1. Extract reasoning and clean solution
        reasoning_res = self.budget_controller.process_completion(raw_text)

        # 2. Tier 1: Ground-Truth Verifier Execution
        v_res = verifier.verify(problem, reasoning_res.clean_solution)
        passed = v_res.passed
        terminal_reward = v_res.reward

        # 3. Tier 2: Step-level PRM scoring
        step_scores: List[float] = []
        if self.prm is not None and reasoning_res.reasoning_text:
            # Segment steps by line breaks
            steps = [s.strip() for s in reasoning_res.reasoning_text.splitlines() if s.strip()]
            if steps:
                if step_encoder is not None:
                    # Use provided encoder to convert step strings to tensors
                    step_tensors = step_encoder(steps)  # (num_steps, d_model)
                else:
                    # Mock/deterministic feature embedding for testing without loaded LLM
                    d_model = self.prm.config.d_model
                    step_tensors = torch.randn(len(steps), d_model)

                with torch.no_grad():
                    scores_tensor = self.prm(step_tensors)
                    step_scores = scores_tensor.tolist() if scores_tensor.dim() == 1 else scores_tensor.squeeze(0).tolist()
                    if isinstance(step_scores, float):
                        step_scores = [step_scores]
        else:
            # Default neutral scores if no PRM is provided
            step_scores = [1.0 if passed else -0.5]

        # 4. Combined scoring with strict verifier priority
        agg = self.aggregator.aggregate(
            terminal_passed=passed,
            terminal_reward=terminal_reward,
            step_scores=step_scores,
        )

        return CandidateResult(
            candidate_id=candidate_id,
            raw_text=raw_text,
            clean_solution=reasoning_res.clean_solution,
            reasoning_text=reasoning_res.reasoning_text,
            reasoning_tokens_used=reasoning_res.reasoning_tokens_used,
            verifier_result=v_res,
            step_scores=step_scores,
            combined_score=agg["combined_score"],
            passed=passed,
        )

    def select_best(
        self,
        candidates: List[CandidateResult],
    ) -> Tuple[CandidateResult, str]:
        """
        Select the best candidate among all evaluated rollouts.
        
        Selection logic:
        1. If one or more candidates passed the verifier:
           Pick the passing candidate with the highest combined_score (PRM step quality).
        2. If none passed:
           Pick the candidate with the highest combined_score (best-effort partial reasoning).
        """
        if not candidates:
            raise ValueError("No candidates provided for selection.")

        passing = [c for c in candidates if c.passed]
        if passing:
            # Rank passing candidates by combined_score (PRM tie-breaking)
            best = max(passing, key=lambda c: c.combined_score)
            reason = f"Selected highest-quality passing candidate ({len(passing)}/{len(candidates)} passed verifier)"
            return best, reason

        # Zero passed: rank failing candidates by best-effort PRM score
        best = max(candidates, key=lambda c: c.combined_score)
        reason = f"All {len(candidates)} candidates failed verifier; selected candidate with highest PRM partial score"
        return best, reason

    def run_search(
        self,
        problem: Problem,
        verifier: Verifier,
        candidate_generator: Callable[[int], str],
        step_encoder: Optional[Callable[[str], torch.Tensor]] = None,
    ) -> SearchResult:
        """
        Execute full Best-of-N search over candidate_generator.
        
        Args:
            problem: Target Problem to solve.
            verifier: Ground-truth Verifier.
            candidate_generator: Callable taking candidate_idx -> generated raw text.
            step_encoder: Optional step embedding encoder.
            
        Returns:
            SearchResult detailing best candidate and comparison metrics.
        """
        start_time = time.perf_counter()
        candidates: List[CandidateResult] = []

        for i in range(self.config.num_candidates):
            raw_output = candidate_generator(i)
            c_res = self.evaluate_candidate(
                candidate_id=i,
                raw_text=raw_output,
                problem=problem,
                verifier=verifier,
                step_encoder=step_encoder,
            )
            candidates.append(c_res)

        best_cand, reason = self.select_best(candidates)
        elapsed = time.perf_counter() - start_time

        num_passed = sum(1 for c in candidates if c.passed)

        return SearchResult(
            best_candidate=best_cand,
            all_candidates=candidates,
            num_candidates=len(candidates),
            num_passed=num_passed,
            pass_at_k=(num_passed > 0),
            selection_reason=reason,
            elapsed_seconds=elapsed,
        )
