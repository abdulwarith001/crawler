"""
Document-Isolated Sequence Packing Module for SFT Training.

Concatenates multiple independent conversation samples into full-length sequences (e.g. 4096 tokens)
without cross-contamination between conversations.

Features:
- Document-Isolated Block Causal Masking: Token j in Document B cannot attend to tokens in Document A or C.
- Prevents <eos> leakage: Model never learns that <eos> means "continue as another user".
- Up to 3x training throughput improvement by eliminating padding waste.
"""

from typing import Any, Dict, List, Optional
import torch
from torch.utils.data import Dataset as TorchDataset

from llm.sft.train.dataset import SFTDataset


def build_document_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """
    Build a 4D document-isolated causal attention mask.
    
    Args:
        doc_ids: 1D integer tensor of shape (L,) containing document indices for each token.
        
    Returns:
        4D boolean tensor of shape (1, 1, L, L) where True indicates permitted attention,
        and False indicates masked attention (cross-document or future token).
    """
    seq_len = doc_ids.shape[0]
    # Step 1: Causal lower-triangular mask (j <= i)
    indices = torch.arange(seq_len, device=doc_ids.device)
    causal_mask = indices.unsqueeze(0) <= indices.unsqueeze(1)  # (L, L): row i, col j

    # Step 2: Document equivalence mask (doc_ids[i] == doc_ids[j])
    # Tokens with doc_id == -1 (padding) cannot attend to anything or be attended to
    doc_match_mask = (doc_ids.unsqueeze(0) == doc_ids.unsqueeze(1)) & (doc_ids.unsqueeze(0) >= 0)

    # Step 3: Combine causal constraint and document isolation
    final_mask = causal_mask & doc_match_mask
    return final_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)


class PackedSFTDataset(TorchDataset):
    """
    Sequence-packed SFT Dataset providing document-isolated packed batches.
    """

    def __init__(
        self,
        base_dataset: SFTDataset,
        max_seq_len: int = 4096,
        pad_token_id: int = 0,
        ignore_index: int = -100,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index

        self.packed_samples: List[Dict[str, torch.Tensor]] = []
        self._pack_dataset(base_dataset)

    def _pack_dataset(self, base_dataset: SFTDataset) -> None:
        """Greedily pack samples into fixed max_seq_len windows."""
        current_input_ids: List[int] = []
        current_labels: List[int] = []
        current_doc_ids: List[int] = []
        doc_counter = 0

        for idx in range(len(base_dataset)):
            sample = base_dataset[idx]
            inp = sample["input_ids"].tolist()
            lbl = sample["labels"].tolist()
            sample_len = len(inp)

            # If a single sample exceeds max_seq_len, truncate it
            if sample_len > self.max_seq_len:
                inp = inp[:self.max_seq_len]
                lbl = lbl[:self.max_seq_len]
                sample_len = self.max_seq_len

            # Check if sample fits in current pack
            if len(current_input_ids) + sample_len <= self.max_seq_len:
                current_input_ids.extend(inp)
                current_labels.extend(lbl)
                current_doc_ids.extend([doc_counter] * sample_len)
                doc_counter += 1
            else:
                # Finalize current pack and start new one
                if current_input_ids:
                    self._finalize_pack(current_input_ids, current_labels, current_doc_ids)
                current_input_ids = list(inp)
                current_labels = list(lbl)
                doc_counter = 0
                current_doc_ids = [doc_counter] * sample_len
                doc_counter += 1

        if current_input_ids:
            self._finalize_pack(current_input_ids, current_labels, current_doc_ids)

    def _finalize_pack(
        self,
        input_ids: List[int],
        labels: List[int],
        doc_ids: List[int],
    ) -> None:
        pack_len = len(input_ids)
        pad_len = self.max_seq_len - pack_len

        if pad_len > 0:
            input_ids.extend([self.pad_token_id] * pad_len)
            labels.extend([self.ignore_index] * pad_len)
            doc_ids.extend([-1] * pad_len)  # -1 indicates padding

        inp_tensor = torch.tensor(input_ids, dtype=torch.long)
        lbl_tensor = torch.tensor(labels, dtype=torch.long)
        doc_tensor = torch.tensor(doc_ids, dtype=torch.long)

        self.packed_samples.append({
            "input_ids": inp_tensor,
            "labels": lbl_tensor,
            "doc_ids": doc_tensor,
        })

    def __len__(self) -> int:
        return len(self.packed_samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.packed_samples[idx]
        # Build document-isolated causal mask on demand to avoid holding dense (L, L) masks in CPU RAM
        mask = build_document_causal_mask(sample["doc_ids"]).squeeze(0)  # (1, L, L)
        return {
            "input_ids": sample["input_ids"],
            "labels": sample["labels"],
            "attention_mask": mask,
        }
