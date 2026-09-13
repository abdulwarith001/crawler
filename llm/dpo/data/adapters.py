"""
DPO Source Adapters for Hugging Face, Local Datasets, and Nylon Identity.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional
from llm.dpo.data.models import DPOPreferencePair


class BaseDPOAdapter:
    """Abstract base adapter for preference sources."""
    def load_pairs(self, max_quota: Optional[int] = None) -> List[DPOPreferencePair]:
        raise NotImplementedError



class NylonIdentityDPOAdapter(BaseDPOAdapter):
    """
    Generates high-priority preference pairs that directly teach the model
    to choose its true Nylon V1 identity (created by Abdulwarith) and reject
    competitor AI identities, generic AI filler, and false premises.
    """

    def load_pairs(self, max_quota: Optional[int] = None) -> List[DPOPreferencePair]:
        from llm.dpo.data.identity_pairs import NYLON_IDENTITY_PAIRS
        pairs = list(NYLON_IDENTITY_PAIRS)
        if max_quota and len(pairs) > max_quota:
            pairs = pairs[:max_quota]
        return pairs


class NylonSafetyDPOAdapter(BaseDPOAdapter):
    """
    Generates high-priority preference pairs that directly teach non-preachy refusals,
    constructive redirects, safety anti-sycophancy, benign compliance, and strict
    constraint adherence without moralizing.
    """

    def load_pairs(self, max_quota: Optional[int] = None) -> List[DPOPreferencePair]:
        from llm.dpo.data.safety_pairs import NYLON_SAFETY_PAIRS
        pairs = list(NYLON_SAFETY_PAIRS)
        if max_quota and len(pairs) > max_quota:
            pairs = pairs[:max_quota]
        return pairs


class LocalJSONLDPOAdapter(BaseDPOAdapter):
    """Loads preference pairs from local JSONL files."""
    def __init__(self, file_path: str, domain: str = "general") -> None:
        self.file_path = file_path
        self.domain = domain

    def load_pairs(self, max_quota: Optional[int] = None) -> List[DPOPreferencePair]:
        if not os.path.exists(self.file_path):
            return []
        pairs: List[DPOPreferencePair] = []
        with open(self.file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    if "prompt" in data and "chosen" in data and "rejected" in data:
                        pairs.append(DPOPreferencePair(
                            prompt=data["prompt"],
                            chosen=data["chosen"],
                            rejected=data["rejected"],
                            domain=data.get("domain", self.domain),
                            source="local_jsonl",
                        ))
                        if max_quota and len(pairs) >= max_quota:
                            break
                except json.JSONDecodeError:
                    continue
        return pairs


class HuggingFaceDPOAdapter(BaseDPOAdapter):
    """Loads and standardizes public preference datasets from Hugging Face."""
    def __init__(
        self,
        dataset_name: str = "HuggingFaceH4/ultrafeedback_binarized",
        split: str = "train_prefs",
        domain: str = "general",
        name: str = "hf_dpo",
    ) -> None:
        self.dataset_name = dataset_name
        self.split = split
        self.domain = domain
        self.name = name

    def load_pairs(self, max_quota: Optional[int] = None) -> List[DPOPreferencePair]:
        try:
            from datasets import load_dataset
            print(f"[HuggingFaceAdapter] Downloading '{self.dataset_name}' ({self.split})...")
            ds = load_dataset(self.dataset_name, split=self.split)
            pairs: List[DPOPreferencePair] = []
            
            for item in ds:
                if item.get("instruction") and item.get("input"):
                    prompt = f"{str(item['instruction']).strip()}\n\n{str(item['input']).strip()}"
                else:
                    prompt = (
                        item.get("prompt")
                        or item.get("instruction")
                        or item.get("query")
                        or item.get("question")
                        or item.get("input")
                        or item.get("problem")
                        or ""
                    )

                chosen = (
                    item.get("chosen")
                    or item.get("accepted")
                    or item.get("chosen_response")
                    or item.get("positive")
                    or item.get("preferred")
                    or item.get("answer")
                    or item.get("response")
                    or ""
                )

                rejected = (
                    item.get("rejected")
                    or item.get("rejected_response")
                    or item.get("negative")
                    or item.get("dispreferred")
                    or ""
                )

                # Special case: Anthropic/hh-rlhf format (\n\nHuman: ... \n\nAssistant: ...)
                if not prompt and isinstance(chosen, str) and "\n\nHuman:" in chosen:
                    if "\n\nAssistant:" in chosen and "\n\nAssistant:" in str(rejected):
                        parts_c = chosen.split("\n\nAssistant:")
                        prompt = parts_c[0].replace("\n\nHuman:", "").strip()
                        chosen = parts_c[1].strip()
                        parts_r = str(rejected).split("\n\nAssistant:")
                        rejected = parts_r[1].strip()

                # Handle multi-message conversation arrays (e.g. UltraFeedback / OpenAI format)
                if isinstance(chosen, list):
                    chosen = chosen[-1].get("content", "") if chosen and isinstance(chosen[-1], dict) else str(chosen)
                if isinstance(rejected, list):
                    rejected = rejected[-1].get("content", "") if rejected and isinstance(rejected[-1], dict) else str(rejected)

                # Special case: CodeFeedback / pairwise rating comparisons
                if not rejected and "comparison" in item:
                    comp = item["comparison"]
                    if isinstance(comp, list) and len(comp) >= 2:
                        chosen = comp[0]
                        rejected = comp[1]

                prompt_str = str(prompt).strip()
                chosen_str = str(chosen).strip()
                rejected_str = str(rejected).strip()

                if prompt_str and chosen_str and rejected_str:
                    pairs.append(DPOPreferencePair(
                        prompt=prompt_str,
                        chosen=chosen_str,
                        rejected=rejected_str,
                        domain=self.domain,
                        source=self.name,
                    ))
                    if max_quota and len(pairs) >= max_quota:
                        break

            return pairs
        except ImportError:
            print(f"[HuggingFaceAdapter Warning] 'datasets' library not installed. Cannot load '{self.dataset_name}'.")
            return []
        except Exception as e:
            print(f"[HuggingFaceAdapter Warning] Failed to load '{self.dataset_name}': {e}")
            return []



