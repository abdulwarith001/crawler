"""
Multimodal Input Abstraction and Sequence Splicing Module.

Provides:
1. MultimodalInput: Strongly typed dataclass encapsulating input_ids, images, image_spans,
   attention masks, and explicit position_ids.
2. splice_multimodal_embeddings: High-efficiency continuous embedding tensor construction,
   splicing visual tokens into text embeddings with deterministic row-major coordinates.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn


@dataclass
class MultimodalInput:
    """
    Encapsulates a multimodal prompt containing both text tokens and visual components.

    Attributes:
        input_ids: Long tensor of token IDs representing text scaffolding (B, text_seq_len).
        images: Optional list of preprocessed image tensors (B, 3, H, W).
        image_spans: Optional list of (start_idx, end_idx) specifying where each image's
                     visual tokens should be spliced into the output embedding sequence.
        attention_mask: Optional attention mask tensor (B, total_seq_len).
        position_ids: Optional explicit 1D position coordinates (B, total_seq_len).
    """
    input_ids: torch.Tensor
    images: Optional[List[torch.Tensor]] = None
    image_spans: Optional[List[Tuple[int, int]]] = None
    attention_mask: Optional[torch.Tensor] = None
    position_ids: Optional[torch.Tensor] = None


def _splice_single_sample(
    text_embeddings: torch.Tensor,
    visual_tokens: Optional[torch.Tensor],
    insert_indices: List[int],
) -> torch.Tensor:
    """Splices visual tokens into a single sample's text embeddings (1, L_text, D)."""
    if visual_tokens is None or not insert_indices:
        return text_embeddings

    l_text = text_embeddings.shape[1]
    if visual_tokens.dim() == 3:
        # (1, num_vis_tokens, D) -> (1, 1, num_vis_tokens, D)
        visual_tokens = visual_tokens.unsqueeze(1)

    num_images = visual_tokens.shape[1]
    if len(insert_indices) != num_images:
        raise ValueError(
            f"Number of insert indices ({len(insert_indices)}) must match number of images ({num_images})"
        )

    sorted_pairs = sorted(enumerate(insert_indices), key=lambda pair: pair[1])
    chunks = []
    current_idx = 0

    for img_idx, insert_at in sorted_pairs:
        if insert_at > current_idx:
            chunks.append(text_embeddings[:, current_idx:insert_at, :])
            current_idx = insert_at
        chunks.append(visual_tokens[:, img_idx, :, :])

    if current_idx < l_text:
        chunks.append(text_embeddings[:, current_idx:, :])

    return torch.cat(chunks, dim=1)


def splice_multimodal_embeddings(
    text_embeddings: torch.Tensor,
    visual_tokens: Optional[torch.Tensor],
    image_insert_indices: Union[List[int], List[List[int]]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Splices visual tokens into a sequence of text embeddings at specified token indices.

    Supports both:
    1. Uniform insert indices across batch: image_insert_indices is List[int], e.g. [5]
    2. Per-sample insert indices: image_insert_indices is List[List[int]], e.g. [[5], [5]]

    Args:
        text_embeddings: Float tensor of shape (B, L_text, D).
        visual_tokens: Float tensor of shape (B, num_visual_tokens, D)
                       or (B, num_images, num_visual_tokens, D).
        image_insert_indices: List of integer indices indicating where each image is inserted,
                              either uniform for the batch or per-sample.

    Returns:
        Tuple of (spliced_embeddings, position_ids) where:
            - spliced_embeddings has shape (B, L_total, D)
            - position_ids has shape (B, L_total) with values [0, 1, ..., L_total - 1]
    """
    b, l_text, d = text_embeddings.shape
    device = text_embeddings.device
    dtype = text_embeddings.dtype

    if visual_tokens is None or not image_insert_indices:
        pos_ids = torch.arange(l_text, dtype=torch.long, device=device).unsqueeze(0).expand(b, -1)
        return text_embeddings, pos_ids

    # Check if indices are per-sample: List[List[int]]
    is_per_sample = isinstance(image_insert_indices, list) and len(image_insert_indices) > 0 and isinstance(image_insert_indices[0], list)

    if not is_per_sample:
        # Uniform insertion across all batch elements
        indices_list = image_insert_indices  # type: ignore[assignment]
        if visual_tokens.dim() == 4:
            num_images = visual_tokens.shape[1]
        elif visual_tokens.dim() == 3:
            visual_tokens = visual_tokens.unsqueeze(1)
            num_images = 1
        else:
            raise ValueError(f"visual_tokens must be 3D or 4D, got shape {tuple(visual_tokens.shape)}")

        if len(indices_list) != num_images:
            raise ValueError(
                f"Number of insert indices ({len(indices_list)}) must match number of images ({num_images})"
            )

        sorted_pairs = sorted(enumerate(indices_list), key=lambda pair: pair[1])
        spliced_chunks = []
        current_text_idx = 0

        for img_idx, insert_at in sorted_pairs:
            if insert_at > current_text_idx:
                chunk = text_embeddings[:, current_text_idx:insert_at, :]
                spliced_chunks.append(chunk)
                current_text_idx = insert_at

            img_chunk = visual_tokens[:, img_idx, :, :]
            spliced_chunks.append(img_chunk)

        if current_text_idx < l_text:
            spliced_chunks.append(text_embeddings[:, current_text_idx:, :])

        spliced_embeddings = torch.cat(spliced_chunks, dim=1)
        total_seq_len = spliced_embeddings.shape[1]
        position_ids = torch.arange(total_seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(b, -1)
        return spliced_embeddings, position_ids

    # Per-sample insertion
    sample_spliced = []
    max_len = 0

    for i in range(b):
        sample_text = text_embeddings[i : i + 1]
        sample_indices = image_insert_indices[i]  # type: ignore[index]
        sample_vis = visual_tokens[i : i + 1] if (visual_tokens is not None and i < visual_tokens.shape[0]) else None

        spliced_i = _splice_single_sample(sample_text, sample_vis, sample_indices)
        sample_spliced.append(spliced_i)
        if spliced_i.shape[1] > max_len:
            max_len = spliced_i.shape[1]

    # Pad if lengths differ (e.g. mixed image/text batch)
    padded_spliced = []
    for s in sample_spliced:
        cur_len = s.shape[1]
        if cur_len < max_len:
            pad = torch.zeros((1, max_len - cur_len, d), dtype=dtype, device=device)
            s = torch.cat([s, pad], dim=1)
        padded_spliced.append(s)

    spliced_embeddings = torch.cat(padded_spliced, dim=0)
    position_ids = torch.arange(max_len, dtype=torch.long, device=device).unsqueeze(0).expand(b, -1)
    return spliced_embeddings, position_ids

