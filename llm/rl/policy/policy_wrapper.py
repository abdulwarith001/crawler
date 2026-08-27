"""
Policy model wrapper for Verifiable Reasoning Reinforcement Learning.
Wraps the existing GPTModel and Tokenizer without altering any transformer architecture.
"""

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer


class VerifiableRLPolicy(nn.Module):
    """
    Wrapper around GPTModel for reasoning generation, action masking, and differentiable logprob evaluation.
    """

    def __init__(
        self,
        model: GPTModel,
        tokenizer: Tokenizer,
        train_reasoning: bool = True,
        train_solution: bool = True,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.train_reasoning = train_reasoning
        self.train_solution = train_solution
        self.device = device or next(model.parameters()).device

    def format_initial_prompt(self, problem_prompt: str) -> str:
        return (
            f"<problem>\n{problem_prompt.strip()}\n</problem>\n"
            f"Think through the problem step-by-step inside <reasoning>...</reasoning>, then provide the final Python code inside <solution>...</solution>.\n"
            f"<reasoning>\n"
        )

    def format_retry_prompt(self, problem_prompt: str, previous_response: str, feedback: str) -> str:
        return (
            f"<problem>\n{problem_prompt.strip()}\n</problem>\n"
            f"<previous_attempt>\n{previous_response.strip()}\n</previous_attempt>\n"
            f"<feedback>\n{feedback.strip()}\n</feedback>\n"
            f"Analyze why the previous attempt failed based on the verifier feedback inside <reasoning>...</reasoning>, then provide the corrected Python code inside <solution>...</solution>.\n"
            f"<reasoning>\n"
        )

    def parse_reasoning_and_solution(self, text: str) -> Tuple[str, str]:
        """
        Parses generated text into reasoning and solution sections.
        """
        reasoning = ""
        solution = ""

        # Extract reasoning
        if "<reasoning>" in text and "</reasoning>" in text:
            r_part = text.split("<reasoning>")[1].split("</reasoning>")[0]
            reasoning = r_part.strip()
        elif "</reasoning>" in text:
            reasoning = text.split("</reasoning>")[0].strip()

        # Extract solution
        if "<solution>" in text and "</solution>" in text:
            s_part = text.split("<solution>")[1].split("</solution>")[0]
            solution = s_part.strip()
        elif "<solution>" in text:
            solution = text.split("<solution>")[1].strip()
        elif "</reasoning>" in text:
            solution = text.split("</reasoning>")[1].strip()
        else:
            solution = text.strip()

        return reasoning, solution

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop_strings: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Autoregressively generates reasoning and solution tokens.
        """
        self.model.eval()
        default_stops = ["</solution>", "<eos>", "<|endoftext|>", "<|startofdoc|>", "<|im_end|>"]
        stop_strings = list(set((stop_strings or []) + default_stops))

        prompt_ids = self.tokenizer.encode(prompt, allowed_special=True)
        max_ctx = getattr(self.model.model_config, "context_length", 2048)
        if max_new_tokens >= max_ctx:
            max_new_tokens = max(1, max_ctx // 2)

        available_prompt_len = max(1, max_ctx - max_new_tokens)
        if len(prompt_ids) > available_prompt_len:
            prompt_ids = prompt_ids[-available_prompt_len:]

        if not prompt_ids:
            prompt_ids = [0]

        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        generated_ids: List[int] = []

        eos_id = getattr(self.tokenizer, "eot_token", None) or getattr(self.tokenizer, "eos_token_id", None)
        special_ids = set()
        if eos_id is not None:
            special_ids.add(eos_id)
        if hasattr(self.tokenizer, "special_tokens"):
            for s_tok, s_id in self.tokenizer.special_tokens.items():
                if s_tok in ["<eos>", "<|endoftext|>", "<|startofdoc|>", "<|im_end|>"]:
                    special_ids.add(s_id)

        for _ in range(max_new_tokens):
            if input_tensor.size(1) >= max_ctx:
                break

            logits = self.model(input_tensor)
            next_logits = logits[:, -1, :].clone()

            if temperature <= 1e-4:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    next_logits = next_logits.masked_fill(indices_to_remove, -float("Inf"))

                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            token_id = next_token.item()
            generated_ids.append(token_id)
            input_tensor = torch.cat([input_tensor, next_token], dim=1)

            if token_id in special_ids:
                break

            # Check stop strings
            decoded_so_far = self.tokenizer.decode(generated_ids)
            if any(stop_s in decoded_so_far for stop_s in stop_strings):
                break

        full_generated_text = self.tokenizer.decode(generated_ids)
        # Trim any trailing stop strings or pretraining doc boundaries
        for s_stop in ["<eos>", "<|endoftext|>", "<|startofdoc|>", "<|im_end|>"]:
            if s_stop in full_generated_text:
                full_generated_text = full_generated_text.split(s_stop)[0].strip()
        reasoning, solution = self.parse_reasoning_and_solution(full_generated_text)

        # Build token action mask
        prompt_len = len(prompt_ids)
        total_len = prompt_len + len(generated_ids)
        full_tokens = prompt_ids + generated_ids
        action_mask = [0] * prompt_len + [1] * len(generated_ids)

        return {
            "prompt": prompt,
            "full_text": full_generated_text,
            "reasoning": reasoning,
            "solution": solution,
            "prompt_tokens": prompt_ids,
            "response_tokens": generated_ids,
            "full_tokens": full_tokens,
            "action_mask": action_mask,
        }

    def compute_logprobs_and_entropy(
        self,
        input_ids: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes token-level log probabilities, trajectory logprobs, and entropy on action tokens.
        
        Args:
            input_ids: (B, T) LongTensor of token IDs.
            action_mask: (B, T) Binary mask (1 for trainable action tokens, 0 for masked/prompt tokens).

        Returns:
            token_logprobs: (B, T-1) log probabilities of tokens.
            summed_logprobs: (B,) sum of log probabilities over action tokens.
            mean_entropy: (B,) mean policy entropy over action tokens.
        """
        logits = self.model(input_ids)  # (B, T, V)

        # Align shifted logits and labels
        shift_logits = logits[:, :-1, :].contiguous()  # (B, T-1, V)
        shift_labels = input_ids[:, 1:].contiguous()   # (B, T-1)
        shift_mask = action_mask[:, 1:].contiguous().to(shift_logits.dtype)  # (B, T-1)

        # Token-level log probabilities
        log_probs = F.log_softmax(shift_logits, dim=-1)  # (B, T-1, V)
        token_log_probs = torch.gather(log_probs, -1, shift_labels.unsqueeze(-1)).squeeze(-1)  # (B, T-1)

        # Masked trajectory logprobs
        masked_log_probs = token_log_probs * shift_mask
        summed_logprobs = masked_log_probs.sum(dim=-1)  # (B,)

        # Categorical entropy on action tokens
        probs = F.softmax(shift_logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)  # (B, T-1)
        mask_sums = shift_mask.sum(dim=-1).clamp(min=1.0)
        mean_entropy = (entropy * shift_mask).sum(dim=-1) / mask_sums  # (B,)

        return token_log_probs, summed_logprobs, mean_entropy
