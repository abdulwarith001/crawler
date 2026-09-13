"""
DPO Preference Pair Dataset Module.
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple
import torch
from torch.utils.data import Dataset
from llm.dpo.data.formatting import DPOFormatter
from llm.dpo.data.collate import DPODataCollator

__all__ = ["DPODataset", "DPODataCollator"]


class DPODataset(Dataset):
    """
    Dataset for Direct Preference Optimization (DPO).
    
    Expects JSONL records with:
        {"prompt": "...", "chosen": "...", "rejected": "..."}
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: Any,
        max_seq_len: int = 2048,
    ) -> None:
        """
        Initialize DPODataset.
        
        Args:
            data_path: Path to JSONL preference dataset file.
            tokenizer: Tokenizer instance with encode() and decode() methods.
            max_seq_len: Maximum sequence context length (default: 2048).
        """
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.formatter = DPOFormatter()
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)
        self.pad_token_id = getattr(tokenizer, "pad_token_id", self.eos_token_id or 0)

        self.samples: List[Dict[str, Any]] = []
        self._load_dataset()

    def _load_dataset(self) -> None:
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"DPO dataset not found at: {self.data_path}")

        with open(self.data_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    if "prompt" in data and "chosen" in data and "rejected" in data:
                        self.samples.append({
                            "prompt": data["prompt"],
                            "chosen": data["chosen"],
                            "rejected": data["rejected"],
                            "domain": data.get("domain", "general"),
                        })
                except json.JSONDecodeError as e:
                    print(f"[DPODataset Warning] Skipping malformed JSON on line {line_idx + 1}: {e}")

        if len(self.samples) == 0:
            raise ValueError(f"No valid preference pairs found in: {self.data_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def _encode_sequence(
        self,
        prompt_text: str,
        response_text: str,
    ) -> Tuple[List[int], List[int]]:
        """
        Encode prompt + response with prompt positions masked to -100.
        """
        formatted_prompt = self.formatter.format_prompt(prompt_text)
        formatted_response = self.formatter.format_response(response_text)

        prompt_ids = self.tokenizer.encode(formatted_prompt)
        response_ids = self.tokenizer.encode(formatted_response)

        input_ids = prompt_ids + response_ids
        labels = ([-100] * len(prompt_ids)) + response_ids

        if len(input_ids) > self.max_seq_len:
            input_ids = input_ids[:self.max_seq_len]
            labels = labels[:self.max_seq_len]

        return input_ids, labels

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        prompt = item["prompt"]
        chosen = item["chosen"]
        rejected = item["rejected"]

        chosen_ids, chosen_labels = self._encode_sequence(prompt, chosen)
        rejected_ids, rejected_labels = self._encode_sequence(prompt, rejected)

        return {
            "chosen_input_ids": chosen_ids,
            "chosen_labels": chosen_labels,
            "rejected_input_ids": rejected_ids,
            "rejected_labels": rejected_labels,
            "domain": item.get("domain", "general"),
        }
