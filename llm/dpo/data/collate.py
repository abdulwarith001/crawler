"""
DPO Dynamic Batch Collation Module.
"""

from typing import Any, Dict, List
import torch


class DPODataCollator:
    """
    Dynamic padding data collator for DPO batches.
    Pads chosen and rejected sequences to the maximum length within the batch.
    """

    def __init__(self, pad_token_id: int = 0, max_seq_len: int = 2048) -> None:
        self.pad_token_id = pad_token_id
        self.max_seq_len = max_seq_len

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_chosen_len = max(len(x["chosen_input_ids"]) for x in batch)
        max_rejected_len = max(len(x["rejected_input_ids"]) for x in batch)
        max_batch_len = min(self.max_seq_len, max(max_chosen_len, max_rejected_len))

        batch_size = len(batch)

        chosen_input_ids = torch.full((batch_size, max_batch_len), self.pad_token_id, dtype=torch.long)
        chosen_labels = torch.full((batch_size, max_batch_len), -100, dtype=torch.long)
        chosen_attention_mask = torch.zeros((batch_size, max_batch_len), dtype=torch.long)

        rejected_input_ids = torch.full((batch_size, max_batch_len), self.pad_token_id, dtype=torch.long)
        rejected_labels = torch.full((batch_size, max_batch_len), -100, dtype=torch.long)
        rejected_attention_mask = torch.zeros((batch_size, max_batch_len), dtype=torch.long)

        for i, item in enumerate(batch):
            c_len = min(len(item["chosen_input_ids"]), max_batch_len)
            chosen_input_ids[i, :c_len] = torch.tensor(item["chosen_input_ids"][:c_len], dtype=torch.long)
            chosen_labels[i, :c_len] = torch.tensor(item["chosen_labels"][:c_len], dtype=torch.long)
            chosen_attention_mask[i, :c_len] = 1

            r_len = min(len(item["rejected_input_ids"]), max_batch_len)
            rejected_input_ids[i, :r_len] = torch.tensor(item["rejected_input_ids"][:r_len], dtype=torch.long)
            rejected_labels[i, :r_len] = torch.tensor(item["rejected_labels"][:r_len], dtype=torch.long)
            rejected_attention_mask[i, :r_len] = 1

        batch_dict = {
            "chosen_input_ids": chosen_input_ids,
            "chosen_labels": chosen_labels,
            "chosen_attention_mask": chosen_attention_mask,
            "rejected_input_ids": rejected_input_ids,
            "rejected_labels": rejected_labels,
            "rejected_attention_mask": rejected_attention_mask,
        }
        if any("domain" in x for x in batch):
            batch_dict["domains"] = [x.get("domain", "general") for x in batch]

        return batch_dict


def dpo_collate_fn(batch: List[Dict[str, Any]], pad_token_id: int = 0, max_seq_len: int = 2048) -> Dict[str, torch.Tensor]:
    """Functional wrapper for DPO collation."""
    return DPODataCollator(pad_token_id=pad_token_id, max_seq_len=max_seq_len)(batch)
