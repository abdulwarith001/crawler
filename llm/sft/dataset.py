"""
PyTorch SFT Dataset Module for Assistant-Only Masked Fine-Tuning.
"""

import json
import os
from typing import Any, Dict, List, Optional
import torch
from torch.utils.data import Dataset as TorchDataset

from llm.sft.formatting import SFTFormatter
from llm.sft.masking import SFTMaskingEngine
from llm.tokenizer.tokenizer import Tokenizer


class SFTDataset(TorchDataset):
    """
    PyTorch Dataset for Assistant-Only Masked Supervised Fine-Tuning.
    
    Supports loading:
    - Raw conversation JSON / JSONL files (with 'messages' arrays)
    - Pre-encoded JSON / JSONL files (with 'input_ids', 'target_ids', 'attention_mask')
    
    Returns tensors:
    - input_ids: (L,) PyTorch LongTensor
    - labels: (L,) PyTorch LongTensor (with -100 for system/user tokens)
    - attention_mask: (L,) PyTorch LongTensor
    """

    def __init__(
        self,
        json_or_jsonl_path: str,
        tokenizer: Tokenizer,
        max_context_length: int = 1024,
    ) -> None:
        if not os.path.exists(json_or_jsonl_path):
            raise FileNotFoundError(f"SFT Dataset file not found: '{json_or_jsonl_path}'")

        self.tokenizer = tokenizer
        self.max_context_length = max_context_length
        self.samples: List[Dict[str, Any]] = []

        if json_or_jsonl_path.endswith(".json") and not json_or_jsonl_path.endswith(".jsonl"):
            with open(json_or_jsonl_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
                if isinstance(raw_data, list):
                    for rec in raw_data:
                        if isinstance(rec, dict):
                            if "input_ids" in rec and "target_ids" in rec:
                                self.samples.append(rec)
                            elif "messages" in rec:
                                tensors = SFTMaskingEngine.build_sft_tensors(
                                    messages=rec["messages"],
                                    tokenizer=tokenizer,
                                    formatter=SFTFormatter,
                                    max_context_length=max_context_length,
                                )
                                tensors["id"] = rec.get("id")
                                tensors["source"] = rec.get("source")
                                self.samples.append(tensors)
        else:
            # JSONL file
            with open(json_or_jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line_str = line.strip()
                    if not line_str:
                        continue
                    try:
                        rec = json.loads(line_str)
                        if isinstance(rec, dict):
                            if "input_ids" in rec and "target_ids" in rec:
                                self.samples.append(rec)
                            elif "messages" in rec and rec["messages"]:
                                tensors = SFTMaskingEngine.build_sft_tensors(
                                    messages=rec["messages"],
                                    tokenizer=tokenizer,
                                    formatter=SFTFormatter,
                                    max_context_length=max_context_length,
                                )
                                tensors["id"] = rec.get("id")
                                tensors["source"] = rec.get("source")
                                self.samples.append(tensors)
                    except Exception:
                        pass

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        inp_ids = sample["input_ids"]
        tgt_ids = sample["target_ids"]
        attn = sample["attention_mask"]

        return {
            "input_ids": torch.tensor(inp_ids, dtype=torch.long),
            "labels": torch.tensor(tgt_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }
