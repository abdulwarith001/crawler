"""
Multimodal Batch Collation and Loss Masking Module for Nylon Vision.

Provides:
1. MultimodalDataCollator: Handles variable-length sequence padding and image batch collation.
2. splice_multimodal_labels: Slices and splices target labels to align with spliced embedding tensors,
   guaranteeing that all 144 visual token positions receive label -100 (ignored by CrossEntropyLoss).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn


class MultimodalDataCollator:
    """
    Collates a list of MultimodalDataset sample dictionaries into a padded training batch.
    """

    def __init__(
        self,
        pad_token_id: int = 3,  # Canonical Nylon <eos> token ID
        ignore_index: int = -100,
        num_visual_tokens: int = 144,
    ) -> None:
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index
        self.num_visual_tokens = num_visual_tokens

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Pads input_ids and labels, collates images, and tracks visual insertion indices.
        """
        batch_size = len(batch)

        # 1. Determine max text sequence length
        max_seq_len = max(len(item["input_ids"]) for item in batch)

        # 2. Allocate padded tensors
        padded_input_ids = torch.full((batch_size, max_seq_len), self.pad_token_id, dtype=torch.long)
        padded_labels = torch.full((batch_size, max_seq_len), self.ignore_index, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.float32)

        images = []
        image_insert_indices = []
        has_images = []

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            padded_input_ids[i, :seq_len] = item["input_ids"]
            padded_labels[i, :seq_len] = item["labels"]
            attention_mask[i, :seq_len] = 1.0

            if item["has_image"] and item["image"] is not None:
                images.append(item["image"])
                image_insert_indices.append(item["image_insert_indices"])
                has_images.append(True)
            else:
                has_images.append(False)
                image_insert_indices.append([])

        stacked_images = torch.stack(images, dim=0) if images else None

        return {
            "input_ids": padded_input_ids,
            "labels": padded_labels,
            "attention_mask": attention_mask,
            "images": stacked_images,
            "image_insert_indices": image_insert_indices,
            "has_images": has_images,
        }


def _splice_single_sample_labels(
    sample_labels: torch.Tensor,
    insert_indices: List[int],
    num_visual_tokens: int,
    ignore_index: int,
) -> torch.Tensor:
    """Splices ignore_index (-100) into a single sample's label tensor (1, L_text)."""
    if not insert_indices:
        return sample_labels

    l_text = sample_labels.shape[1]
    device = sample_labels.device
    sorted_indices = sorted(insert_indices)
    chunks = []
    current_idx = 0

    for insert_at in sorted_indices:
        if insert_at > current_idx:
            chunks.append(sample_labels[:, current_idx:insert_at])
            current_idx = insert_at
        vis_mask = torch.full((1, num_visual_tokens), ignore_index, dtype=torch.long, device=device)
        chunks.append(vis_mask)

    if current_idx < l_text:
        chunks.append(sample_labels[:, current_idx:])

    return torch.cat(chunks, dim=1)


def splice_multimodal_labels(
    text_labels: torch.Tensor,
    image_insert_indices: Union[List[int], List[List[int]]],
    num_visual_tokens: int = 144,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Slices text label tensors and injects ignore_index (-100) across all visual token positions,
    producing an aligned labels tensor matching the spliced inputs_embeds sequence length.

    Supports both:
    1. Uniform insert indices across batch: image_insert_indices is List[int]
    2. Per-sample insert indices: image_insert_indices is List[List[int]]

    Args:
        text_labels: Long tensor of shape (B, L_text).
        image_insert_indices: List of insert indices per image, or per sample.
        num_visual_tokens: Number of visual tokens injected per image (default: 144).
        ignore_index: Cross-entropy ignore index (default: -100).

    Returns:
        Aligned labels tensor of shape (B, L_spliced).
    """
    b, l_text = text_labels.shape
    device = text_labels.device

    if not image_insert_indices:
        return text_labels

    is_per_sample = isinstance(image_insert_indices, list) and len(image_insert_indices) > 0 and isinstance(image_insert_indices[0], list)

    if not is_per_sample:
        sorted_indices = sorted(image_insert_indices)  # type: ignore[type-var]
        spliced_chunks = []
        current_idx = 0

        for insert_at in sorted_indices:
            if insert_at > current_idx:
                chunk = text_labels[:, current_idx:insert_at]
                spliced_chunks.append(chunk)
                current_idx = insert_at

            vis_mask = torch.full((b, num_visual_tokens), ignore_index, dtype=torch.long, device=device)
            spliced_chunks.append(vis_mask)

        if current_idx < l_text:
            spliced_chunks.append(text_labels[:, current_idx:])

        aligned_labels = torch.cat(spliced_chunks, dim=1)
        return aligned_labels

    sample_labels_list = []
    max_len = 0

    for i in range(b):
        sample_lab = text_labels[i : i + 1]
        sample_indices = image_insert_indices[i]  # type: ignore[index]
        spliced_i = _splice_single_sample_labels(sample_lab, sample_indices, num_visual_tokens, ignore_index)
        sample_labels_list.append(spliced_i)
        if spliced_i.shape[1] > max_len:
            max_len = spliced_i.shape[1]

    padded_labels = []
    for s in sample_labels_list:
        cur_len = s.shape[1]
        if cur_len < max_len:
            pad = torch.full((1, max_len - cur_len), ignore_index, dtype=torch.long, device=device)
            s = torch.cat([s, pad], dim=1)
        padded_labels.append(s)

    aligned_labels = torch.cat(padded_labels, dim=0)
    return aligned_labels

