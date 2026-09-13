"""
Autoregressive Sampling and Generation Engine for Nylon Models.

Provides unified, deterministic token-by-token streaming generation with:
- Temperature scaling (greedy argmax when temp <= 0.0)
- Top-K vocabulary truncation
- Top-P (nucleus) cumulative mass filtering
- Multiplicative repetition penalty
- Multi-token stop sequence detection (token IDs and text strings)
- Safe buffering preventing stop sequence leakage to terminal stdout
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, Generator, Iterator, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F


@dataclass
class SamplerConfig:
    """Hyperparameters and constraints for autoregressive generation."""
    max_new_tokens: int = 250
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    stop_token_ids: Optional[Set[int]] = None
    stop_strings: Optional[List[str]] = None
    device: str = "cpu"


@dataclass
class GenerationResult:
    """Outcome and diagnostics of a generation run."""
    text: str
    token_ids: List[int]
    finish_reason: str  # "eos", "stop_string", "max_tokens"
    generation_time: float
    tokens_per_second: float


def resolve_eos_id(tokenizer: Any) -> int:
    """
    Robustly resolves the canonical <eos> token ID across all Tokenizer formats.
    """
    # 1. Check vocab._token_to_id
    vocab_dict = getattr(tokenizer, "vocab", None)
    if vocab_dict is not None:
        token_to_id = getattr(vocab_dict, "_token_to_id", None)
        if isinstance(token_to_id, dict) and "<eos>" in token_to_id:
            return token_to_id["<eos>"]
        special_map = getattr(vocab_dict, "_special_token_to_id", None)
        if isinstance(special_map, dict) and "<eos>" in special_map:
            return special_map["<eos>"]

    # 2. Check tokenizer.encode("<eos>")
    try:
        encoded = tokenizer.encode("<eos>", allowed_special=True)
        if encoded and len(encoded) == 1:
            return encoded[0]
    except Exception:
        pass

    # 3. Fallback to canonical Nylon ID 3
    return 3


def generate_stream(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_ids: List[int],
    config: Optional[SamplerConfig] = None,
) -> Generator[str, None, GenerationResult]:
    """
    Yields decoded text chunks in real-time as tokens are sampled.

    Args:
        model: Loaded GPTModel instance.
        tokenizer: Tokenizer instance with encode/decode methods.
        prompt_ids: List of integer token IDs representing the input prompt.
        config: Optional SamplerConfig.

    Yields:
        Decoded text chunks as they are generated.

    Returns:
        GenerationResult containing full text, token IDs, and timing.
    """
    cfg = config or SamplerConfig()
    if cfg.device and cfg.device != "auto":
        device = torch.device(cfg.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model.eval()

    # Determine EOS ID and stop token IDs
    canon_eos = resolve_eos_id(tokenizer)
    stop_token_ids = set(cfg.stop_token_ids or set())
    stop_token_ids.add(canon_eos)

    stop_strings = list(cfg.stop_strings or [])
    max_stop_len = max((len(s) for s in stop_strings), default=0)

    # Context window bound
    model_config = getattr(model, "model_config", getattr(model, "config", None))
    ctx_len = getattr(model_config, "context_length", 2048)

    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated_ids: List[int] = list(prompt_ids)
    new_token_ids: List[int] = []

    pending_text = ""
    emitted_text = ""
    finish_reason = "max_tokens"

    start_time = time.perf_counter()

    with torch.no_grad():
        for _ in range(cfg.max_new_tokens):
            cond_input = input_tensor if input_tensor.size(1) <= ctx_len else input_tensor[:, -ctx_len:]
            logits = model(cond_input)[:, -1, :]  # Shape: [1, vocab_size]

            # Repetition penalty
            if cfg.repetition_penalty != 1.0 and generated_ids:
                penalty = cfg.repetition_penalty
                unique_ids = set(generated_ids)
                for tid in unique_ids:
                    if tid < logits.size(-1):
                        if logits[0, tid] < 0:
                            logits[0, tid] *= penalty
                        else:
                            logits[0, tid] /= penalty

            # Sampling or greedy argmax
            if cfg.temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1).item()
            else:
                scaled_logits = logits / cfg.temperature

                if cfg.top_k > 0:
                    v, _ = torch.topk(scaled_logits, min(cfg.top_k, scaled_logits.size(-1)))
                    scaled_logits[scaled_logits < v[:, [-1]]] = float("-inf")

                if cfg.top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > cfg.top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    scaled_logits[indices_to_remove] = float("-inf")

                probs = F.softmax(scaled_logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1).item()

            # Check EOS token
            if next_id in stop_token_ids:
                finish_reason = "eos"
                break

            generated_ids.append(next_id)
            new_token_ids.append(next_id)
            input_tensor = torch.cat((input_tensor, torch.tensor([[next_id]], device=device)), dim=1)

            # Decode piece
            piece = tokenizer.decode([next_id], skip_special_tokens=False)
            pending_text += piece

            # Check stop strings
            matched_stop = None
            for s in stop_strings:
                if s in pending_text:
                    matched_stop = s
                    break

            if matched_stop is not None:
                finish_reason = "stop_string"
                # Emit up to start of stop string and terminate
                stop_idx = pending_text.find(matched_stop)
                to_emit = pending_text[:stop_idx]
                if to_emit:
                    yield to_emit
                    emitted_text += to_emit
                pending_text = ""
                break

            # If no stop string matched, yield safe prefix if buffer exceeds max_stop_len
            if max_stop_len > 0:
                if len(pending_text) > max_stop_len:
                    safe_chunk = pending_text[:-max_stop_len]
                    yield safe_chunk
                    emitted_text += safe_chunk
                    pending_text = pending_text[-max_stop_len:]
            else:
                yield pending_text
                emitted_text += pending_text
                pending_text = ""

    # Emit remaining buffer if not terminated by stop string
    if pending_text:
        yield pending_text
        emitted_text += pending_text

    elapsed = max(time.perf_counter() - start_time, 1e-6)
    tokens_per_sec = len(new_token_ids) / elapsed

    return GenerationResult(
        text=emitted_text,
        token_ids=new_token_ids,
        finish_reason=finish_reason,
        generation_time=elapsed,
        tokens_per_second=tokens_per_sec,
    )


def generate_stream_multimodal(
    model: torch.nn.Module,
    tokenizer: Any,
    inputs_embeds: torch.Tensor,
    config: Optional[SamplerConfig] = None,
) -> Iterator[str]:
    """
    Autoregressive streaming generation starting from continuous multimodal embeddings.

    Args:
        model: Nylon GPTModel instance supporting inputs_embeds.
        tokenizer: Tokenizer instance for decoding generated IDs into text.
        inputs_embeds: Float tensor of shape (1, L_prompt, D) containing spliced text + visual tokens.
        config: SamplerConfig instance defining sampling parameters.

    Yields:
        String chunks as they are generated.
    """
    cfg = config or SamplerConfig()
    device = inputs_embeds.device
    model.eval()

    canon_eos = resolve_eos_id(tokenizer)
    stop_token_ids = set(cfg.stop_token_ids or set())
    stop_token_ids.add(canon_eos)

    stop_strings = list(cfg.stop_strings or [])
    max_stop_len = max((len(s) for s in stop_strings), default=0)

    model_config = getattr(model, "model_config", getattr(model, "config", None))
    ctx_len = getattr(model_config, "context_length", 2048)

    cur_embeds = inputs_embeds.clone()
    generated_ids: List[int] = []
    new_token_ids: List[int] = []

    pending_text = ""
    emitted_text = ""
    finish_reason = "max_tokens"
    start_time = time.perf_counter()

    with torch.no_grad():
        for _ in range(cfg.max_new_tokens):
            cond_embeds = cur_embeds if cur_embeds.size(1) <= ctx_len else cur_embeds[:, -ctx_len:, :]
            logits = model(inputs_embeds=cond_embeds)[:, -1, :]

            # Repetition penalty
            if cfg.repetition_penalty != 1.0 and generated_ids:
                penalty = cfg.repetition_penalty
                unique_ids = set(generated_ids)
                for tid in unique_ids:
                    if tid < logits.size(-1):
                        if logits[0, tid] < 0:
                            logits[0, tid] *= penalty
                        else:
                            logits[0, tid] /= penalty

            # Sampling or greedy argmax
            if cfg.temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1).item()
            else:
                scaled_logits = logits / cfg.temperature
                if cfg.top_k > 0:
                    v, _ = torch.topk(scaled_logits, min(cfg.top_k, scaled_logits.size(-1)))
                    scaled_logits[scaled_logits < v[:, [-1]]] = float("-inf")

                if cfg.top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > cfg.top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    scaled_logits[indices_to_remove] = float("-inf")

                probs = F.softmax(scaled_logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1).item()

            if next_id in stop_token_ids:
                finish_reason = "eos"
                break

            generated_ids.append(next_id)
            new_token_ids.append(next_id)

            # Append next token embedding to inputs_embeds
            next_token_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
            next_emb = model.embedding_stack.tok_emb(next_token_tensor)
            cur_embeds = torch.cat((cur_embeds, next_emb), dim=1)

            piece = tokenizer.decode([next_id], skip_special_tokens=False)
            pending_text += piece

            matched_stop = None
            for s in stop_strings:
                if s in pending_text:
                    matched_stop = s
                    break

            if matched_stop is not None:
                finish_reason = "stop_string"
                stop_idx = pending_text.find(matched_stop)
                to_emit = pending_text[:stop_idx]
                if to_emit:
                    yield to_emit
                    emitted_text += to_emit
                pending_text = ""
                break

            if max_stop_len > 0:
                if len(pending_text) > max_stop_len:
                    safe_chunk = pending_text[:-max_stop_len]
                    yield safe_chunk
                    emitted_text += safe_chunk
                    pending_text = pending_text[-max_stop_len:]
            else:
                yield pending_text
                emitted_text += pending_text
                pending_text = ""

    if pending_text:
        yield pending_text
        emitted_text += pending_text

    elapsed = max(time.perf_counter() - start_time, 1e-6)
    tokens_per_sec = len(new_token_ids) / elapsed

    return GenerationResult(
        text=emitted_text,
        token_ids=new_token_ids,
        finish_reason=finish_reason,
        generation_time=elapsed,
        tokens_per_second=tokens_per_sec,
    )


def generate_completion(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_ids: List[int],
    config: Optional[SamplerConfig] = None,
) -> GenerationResult:
    """
    Non-streaming convenience wrapper around generate_stream.
    """
    stream = generate_stream(model, tokenizer, prompt_ids, config=config)
    chunks = []
    try:
        while True:
            chunks.append(next(stream))
    except StopIteration as e:
        result = e.value
        return result

