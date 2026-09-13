"""
Unit and Integration tests for Phase 5 Post-Training:
- Long-Chain-of-Thought (Long-CoT) SFT formatting & code extraction
- Group Relative Policy Optimization (GRPO / DeepSeek-R1 style) algorithm
- Sandboxed execution verifier & unit test reward scoring
- End-to-end GRPO optimization step
"""

import pytest
import torch
import torch.nn as nn

from llm.rl.algorithms import GRPOAlgorithm
from llm.rl.problems.base import Problem
from llm.rl.verifiers.coding import CodingVerifier
from llm.sft.train.formatting import SFTFormatter


class TestLongCoTFormatting:
    """Tests for Long-Chain-of-Thought reasoning formatting."""

    def test_format_reasoning_message(self):
        thought = "Let's analyze edge cases: empty list, single element."
        answer = "```python\ndef solution(nums):\n    return sum(nums)\n```"
        formatted = SFTFormatter.format_reasoning_message(thought, answer)

        assert "<think>" in formatted
        assert "</think>" in formatted
        assert thought in formatted
        assert answer in formatted

    def test_parse_reasoning_response(self):
        response = "<think>\nStep 1: check if n == 0.\nStep 2: return 1.\n</think>\n\ndef factorial(n):\n    return 1 if n == 0 else n * factorial(n-1)"
        thought, answer = SFTFormatter.parse_reasoning_response(response)

        assert "Step 1: check if n == 0." in thought
        assert "def factorial(n):" in answer
        assert "<think>" not in answer

    def test_extract_code_blocks(self):
        markdown_text = """Here is the solution:
```python
def add(a, b):
    return a + b
```
And that is all!"""
        blocks = SFTFormatter.extract_code_blocks(markdown_text)
        assert len(blocks) == 1
        assert blocks[0] == "def add(a, b):\n    return a + b"


class TestGRPOAlgorithm:
    """Tests for Group Relative Policy Optimization (GRPO)."""

    def test_group_advantage_normalization(self):
        # 2 prompts, G=4 completions each -> total 8 samples
        rewards = torch.tensor([1.0, 1.0, 0.0, 0.0,  0.5, 0.0, 1.0, 0.0])
        grpo = GRPOAlgorithm(group_size=4)

        advantages = grpo.compute_group_advantages(rewards)
        assert advantages.shape == (8,)

        # In group 1: rewards [1.0, 1.0, 0.0, 0.0]
        # Mean = 0.5, std = 0.577
        # Samples 0 & 1 should have positive advantage; 2 & 3 should have negative advantage
        assert advantages[0] > 0
        assert advantages[1] > 0
        assert advantages[2] < 0
        assert advantages[3] < 0

    def test_grpo_loss_backward(self):
        grpo = GRPOAlgorithm(group_size=4, kl_weight=0.01)

        summed_logprobs = torch.randn(8, requires_grad=True)
        old_logprobs = summed_logprobs.detach().clone()
        rewards = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0])
        token_logprobs = torch.randn(8, 16)
        ref_token_logprobs = token_logprobs.detach().clone()

        out = grpo.compute_loss(
            summed_logprobs=summed_logprobs,
            rewards=rewards,
            old_logprobs=old_logprobs,
            token_logprobs=token_logprobs,
            ref_token_logprobs=ref_token_logprobs,
        )

        assert out.total_loss is not None
        out.total_loss.backward()
        assert summed_logprobs.grad is not None
        assert not torch.isnan(summed_logprobs.grad).any()


class TestCodingVerifierWithSandbox:
    """Tests for Python sandbox code verification and reward assignment."""

    def test_verify_correct_solution(self):
        verifier = CodingVerifier(timeout_seconds=2.0)
        problem = Problem(
            id="prob_add",
            domain="coding",
            prompt="Write a function add(a, b) that returns the sum.",
            metadata={"language": "python"},
            verifier_config={"test_code": "assert add(2, 3) == 5\nassert add(-1, 1) == 0"},
        )

        response = """<think>
We need to return the sum of two integers a and b.
</think>

```python
def add(a: int, b: int) -> int:
    return a + b
```"""
        result = verifier.verify(problem, response)
        assert result.passed is True
        assert result.reward >= 1.0  # 1.0 + 0.1 format bonus

    def test_verify_failing_solution(self):
        verifier = CodingVerifier(timeout_seconds=2.0)
        problem = Problem(
            id="prob_mult",
            domain="coding",
            prompt="Write a function mult(a, b) returning product.",
            metadata={"language": "python"},
            verifier_config={"test_code": "assert mult(2, 3) == 6"},
        )

        response = """```python
def mult(a, b):
    return a + b  # Bug: returns addition instead of product
```"""
        result = verifier.verify(problem, response)
        assert result.passed is False
        assert result.reward == 0.0
