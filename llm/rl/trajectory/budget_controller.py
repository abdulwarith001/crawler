"""
Deliberation Token Budget Controller for Verifier-Backed Reasoning (o1 Style).

Manages:
- Dynamic allocation of <think>...</think> scratchpad tokens.
- Forced closure when reasoning exceeds configured budget.
- Clean separation of internal deliberation from production user-facing output.
- Ground-truth verification bridge using CodingVerifier and MathVerifier.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple
import torch

from ..problems.base import Problem
from ..verifiers.base import Verifier, VerificationResult


@dataclass
class BudgetConfig:
    """
    Configuration options for reasoning deliberation budgets.
    
    Attributes:
        thinking_budget: Maximum allowed tokens for internal deliberation (default: 1024).
        think_start_token: Delimiter string marking beginning of reasoning (default: '<think>').
        think_end_token: Delimiter string marking end of reasoning (default: '</think>').
        force_closure_on_expiry: Whether to inject </think> if budget runs out (default: True).
        strip_thoughts_for_user: Whether to hide internal deliberation in production output (default: True).
    """
    thinking_budget: int = 1024
    think_start_token: str = "<think>"
    think_end_token: str = "</think>"
    force_closure_on_expiry: bool = True
    strip_thoughts_for_user: bool = True


@dataclass
class ReasoningResult:
    """
    Structured outcome of a deliberation-budgeted generation attempt.
    """
    raw_text: str
    clean_solution: str
    reasoning_text: str
    reasoning_tokens_used: int
    solution_tokens_used: int
    total_tokens_used: int
    budget_exceeded: bool
    forced_closure: bool
    verifier_result: Optional[VerificationResult] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "clean_solution": self.clean_solution,
            "reasoning_text": self.reasoning_text,
            "reasoning_tokens_used": self.reasoning_tokens_used,
            "solution_tokens_used": self.solution_tokens_used,
            "total_tokens_used": self.total_tokens_used,
            "budget_exceeded": self.budget_exceeded,
            "forced_closure": self.forced_closure,
            "verifier_passed": self.verifier_result.passed if self.verifier_result else None,
            "verifier_reward": self.verifier_result.reward if self.verifier_result else None,
            "metadata": self.metadata,
        }


class BudgetController:
    """
    Orchestrates deliberation token budgeting, boundary extraction, and verification.
    """

    def __init__(self, config: Optional[BudgetConfig] = None) -> None:
        self.config = config or BudgetConfig()

    def extract_reasoning_and_solution(
        self,
        raw_text: str,
        tokenizer: Optional[Any] = None,
    ) -> Tuple[str, str, int, int]:
        """
        Deconstruct raw model text into separate reasoning and solution strings.
        
        Args:
            raw_text: Full generated string from the model.
            tokenizer: Optional Tokenizer instance to compute exact token counts.
            
        Returns:
            Tuple of (reasoning_text, clean_solution, reasoning_token_count, solution_token_count).
        """
        start_tag = self.config.think_start_token
        end_tag = self.config.think_end_token

        reasoning = ""
        solution = raw_text

        # Pattern matches <think>(.*?)</think>
        pattern = re.compile(f"{re.escape(start_tag)}(.*?){re.escape(end_tag)}", re.DOTALL | re.IGNORECASE)
        match = pattern.search(raw_text)

        if match:
            reasoning = match.group(1).strip()
            # Solution is everything after </think>
            parts = pattern.split(raw_text)
            if len(parts) >= 3:
                # [before_think, inside_think, after_think]
                solution = parts[2].strip()
            else:
                solution = raw_text.replace(match.group(0), "").strip()
        else:
            # Check for unclosed <think> tag
            if start_tag.lower() in raw_text.lower():
                split_point = raw_text.lower().find(start_tag.lower()) + len(start_tag)
                reasoning = raw_text[split_point:].strip()
                solution = ""

        # Compute token counts
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            reasoning_tokens = len(tokenizer.encode(reasoning, allowed_special=True)) if reasoning else 0
            solution_tokens = len(tokenizer.encode(solution, allowed_special=True)) if solution else 0
        else:
            # Approximate token count (roughly 4 characters per token)
            reasoning_tokens = max(1, len(reasoning) // 4) if reasoning else 0
            solution_tokens = max(1, len(solution) // 4) if solution else 0

        return reasoning, solution, reasoning_tokens, solution_tokens

    def process_completion(
        self,
        raw_text: str,
        tokenizer: Optional[Any] = None,
        problem: Optional[Problem] = None,
        verifier: Optional[Verifier] = None,
    ) -> ReasoningResult:
        """
        Process a completed generation through budget constraints and optional ground-truth verification.
        
        Args:
            raw_text: Full model output text.
            tokenizer: Optional Tokenizer instance.
            problem: Optional Problem instance for verifier evaluation.
            verifier: Optional Verifier instance (CodingVerifier or MathVerifier).
            
        Returns:
            ReasoningResult containing sanitized solution, reasoning metrics, and verification score.
        """
        start_tag = self.config.think_start_token
        end_tag = self.config.think_end_token

        forced_closure = False
        processed_text = raw_text

        # 1. Handle unclosed reasoning tag if configured
        if start_tag.lower() in raw_text.lower() and end_tag.lower() not in raw_text.lower():
            if self.config.force_closure_on_expiry:
                processed_text = raw_text + f"\n{end_tag}\n"
                forced_closure = True

        # 2. Extract segments
        reasoning, solution, r_tokens, s_tokens = self.extract_reasoning_and_solution(
            processed_text, tokenizer=tokenizer
        )

        budget_exceeded = (r_tokens > self.config.thinking_budget)

        # 3. User-facing clean solution
        if self.config.strip_thoughts_for_user:
            display_solution = solution if solution else "[No solution emitted after deliberation]"
        else:
            display_solution = processed_text

        # 4. Run ground-truth verification if verifier is provided
        verifier_res: Optional[VerificationResult] = None
        if verifier is not None and problem is not None:
            # Verifier evaluates the clean solution
            verifier_res = verifier.verify(problem, solution)

        return ReasoningResult(
            raw_text=raw_text,
            clean_solution=display_solution,
            reasoning_text=reasoning,
            reasoning_tokens_used=r_tokens,
            solution_tokens_used=s_tokens,
            total_tokens_used=r_tokens + s_tokens,
            budget_exceeded=budget_exceeded,
            forced_closure=forced_closure,
            verifier_result=verifier_res,
        )
