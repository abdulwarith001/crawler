"""
Generation diagnostics module providing auto-regressive text generation with detailed per-token diagnostics.
"""

import math
import random
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from llm.evaluation.token_utils import decode_single_token, represent_token_string


def generate_tokens_with_diagnostics(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
    top_candidates_count: int = 10,
    seed: Optional[int] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Generate continuation text auto-regressively while capturing token-level diagnostic metrics.
    
    Args:
        model: Instantiated PyTorch GPTModel.
        tokenizer: Instantiated Tokenizer facade.
        prompt: Input text prompt.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature (0.0 = greedy).
        top_k: Top-K filtering.
        top_p: Top-P nucleus filtering.
        repetition_penalty: Repetition penalty scale factor.
        top_candidates_count: Top N candidate tokens to record per step.
        seed: Optional random seed for reproducible sampling.
        device: Target execution device ('cuda' or 'cpu').

    Returns:
        Structured dictionary containing generated text, token IDs, token representations,
        per-step diagnostic candidates, timing, and finish reason.
    """
    model.eval()

    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    start_time = time.perf_counter()

    # 1. Tokenize prompt
    prompt_ids = tokenizer.encode(prompt, allowed_special=True)
    if not prompt_ids:
        prompt_ids = [getattr(tokenizer.vocab, "eos_token_id", 3) or 3]

    # Prompt token diagnostic representations
    prompt_token_diagnostics = []
    for pos, tid in enumerate(prompt_ids):
        tok_str = decode_single_token(tokenizer, tid)
        prompt_token_diagnostics.append({
            "position": pos,
            "token_id": tid,
            "token": represent_token_string(tok_str),
        })

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    context_length = getattr(model, "model_config", None)
    context_length = getattr(context_length, "context_length", 1024)

    generated_ids = prompt_ids.copy()
    newly_generated_ids = []
    generated_token_diagnostics = []

    eos_id = getattr(tokenizer.vocab, "_special_token_to_id", {}).get(
        "<|endoftext|>", getattr(tokenizer.vocab, "_special_token_to_id", {}).get("<eos>", 3)
    )

    finish_reason = "max_tokens"

    with torch.no_grad():
        for step in range(max_new_tokens):
            idx_cond = input_ids[:, -context_length:]
            logits = model(idx_cond)
            logits = logits[:, -1, :]  # Shape: [1, vocab_size]

            # Raw probabilities over full vocabulary before filtering
            raw_probs = F.softmax(logits, dim=-1)[0]

            # Apply repetition penalty if configured
            if repetition_penalty > 1.0:
                for token_id in set(generated_ids):
                    if logits[0, token_id] < 0:
                        logits[0, token_id] *= repetition_penalty
                    else:
                        logits[0, token_id] /= repetition_penalty

            is_greedy = (temperature <= 0.0)

            if is_greedy:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
                filtered_probs = raw_probs
            else:
                scaled_logits = logits / temperature

                # Top-K filtering
                if top_k > 0:
                    v, _ = torch.topk(scaled_logits, min(top_k, scaled_logits.size(-1)))
                    scaled_logits[scaled_logits < v[:, [-1]]] = -float("Inf")

                # Top-P (Nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    scaled_logits[indices_to_remove] = -float("Inf")

                probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                filtered_probs = probs[0]

            token_id = next_token.item()

            # Diagnostic metrics for selected token
            token_prob = float(raw_probs[token_id].item())
            token_log_prob = math.log(max(token_prob, 1e-12))

            # Calculate rank (1-indexed) in un-filtered raw distribution
            sorted_indices = torch.argsort(raw_probs, descending=True)
            rank = int((sorted_indices == token_id).nonzero(as_tuple=True)[0].item()) + 1

            # Extract top N candidates
            k_cand = min(top_candidates_count, raw_probs.size(0))
            top_val, top_idx = torch.topk(raw_probs, k=k_cand)
            top_candidates = []
            for c_prob, c_id in zip(top_val.tolist(), top_idx.tolist()):
                c_tok = decode_single_token(tokenizer, c_id)
                top_candidates.append({
                    "token_id": c_id,
                    "token": represent_token_string(c_tok),
                    "probability": round(c_prob, 6),
                })

            tok_str = decode_single_token(tokenizer, token_id)
            generated_token_diagnostics.append({
                "position": step,
                "token_id": token_id,
                "token": represent_token_string(tok_str),
                "probability": round(token_prob, 6),
                "log_probability": round(token_log_prob, 4),
                "rank": rank,
                "top_candidates": top_candidates,
            })

            if token_id == eos_id:
                finish_reason = "eos"
                break

            generated_ids.append(token_id)
            newly_generated_ids.append(token_id)
            input_ids = torch.cat((input_ids, next_token), dim=1)

    elapsed_seconds = max(1e-6, time.perf_counter() - start_time)
    generated_token_count = len(newly_generated_ids)
    tokens_per_second = generated_token_count / elapsed_seconds if elapsed_seconds > 0 else 0.0

    full_decoded_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    generated_text_only = tokenizer.decode(newly_generated_ids, skip_special_tokens=True) if newly_generated_ids else ""

    return {
        "prompt": prompt,
        "full_text": full_decoded_text,
        "generated_text_only": generated_text_only,
        "finish_reason": finish_reason,
        "elapsed_seconds": round(elapsed_seconds, 4),
        "tokens_per_second": round(tokens_per_second, 2),
        "prompt_token_count": len(prompt_ids),
        "generated_token_count": generated_token_count,
        "total_token_count": len(generated_ids),
        "prompt_ids": prompt_ids,
        "generated_ids": newly_generated_ids,
        "prompt_tokens": prompt_token_diagnostics,
        "generated_tokens": generated_token_diagnostics,
    }
