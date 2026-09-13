"""
ARC Benchmark Adapter: AI2 Reasoning Challenge (Easy & Challenge splits).
"""

import json
import os
from typing import Any, Dict, List, Optional
from .base_adapter import BaseBenchmarkAdapter
from ..mcq_engine import MultipleChoiceExample


class ARCAdapter(BaseBenchmarkAdapter):
    """
    Adapter for AI2 Reasoning Challenge (ARC-Easy & ARC-Challenge).
    """

    @property
    def name(self) -> str:
        return "arc"

    @property
    def version(self) -> str:
        return "1.0.0"

    def get_category_mapping(self) -> Dict[str, str]:
        return {
            "ARC-Easy": "Easy",
            "ARC-Challenge": "Challenge",
        }

    def load_examples(
        self,
        split: str = "validation",
        data_dir: Optional[str] = None,
    ) -> List[MultipleChoiceExample]:
        if data_dir and os.path.exists(data_dir):
            base_dir = data_dir
        else:
            candidates = [
                os.path.join("output", "benchmarks", "arc"),
                os.path.join("evaluations", "benchmarks", "arc"),
                os.path.join("evaluation", "benchmarks", "arc"),
            ]
            base_dir = next((c for c in candidates if os.path.exists(c)), candidates[0])
        split_file = os.path.join(base_dir, f"{split}.jsonl")
        if not os.path.exists(split_file) and os.path.exists(os.path.join(base_dir, "validation.jsonl")):
            split_file = os.path.join(base_dir, "validation.jsonl")
        alt_json = os.path.join(base_dir, f"{split}.json")

        examples: List[MultipleChoiceExample] = []

        if os.path.exists(split_file):
            with open(split_file, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    trimmed = line.strip()
                    if not trimmed:
                        continue
                    item = json.loads(trimmed)
                    subset = item.get("subset", "ARC-Challenge")
                    prompt_text = f"Question: {item['question']}\nAnswer:"
                    raw_choices = item["choices"]
                    choices = [f" {c}" if not str(c).startswith(" ") else str(c) for c in raw_choices]
                    gold_key = str(item["gold_index"]).strip()
                    if gold_key.isdigit():
                        gold_idx = int(gold_key)
                    elif gold_key in ("A", "B", "C", "D", "E"):
                        gold_idx = ord(gold_key) - ord("A")
                    else:
                        gold_idx = 0

                    examples.append(
                        MultipleChoiceExample(
                            id=item.get("id", f"arc_{subset}_{idx}"),
                            prompt=prompt_text,
                            choices=choices,
                            gold_index=gold_idx,
                            category=subset,
                            metadata={"subset": subset},
                        )
                    )
        elif os.path.exists(alt_json):
            with open(alt_json, "r", encoding="utf-8") as f:
                items = json.load(f)
                for idx, item in enumerate(items):
                    subset = item.get("subset", "ARC-Challenge")
                    prompt_text = f"Question: {item['question']}\nAnswer:"
                    choices = [f" {c}" if not str(c).startswith(" ") else str(c) for c in item["choices"]]
                    gold_key = str(item["gold_index"]).strip()
                    gold_idx = int(gold_key) if gold_key.isdigit() else ord(gold_key.upper()) - ord("A")
                    examples.append(
                        MultipleChoiceExample(
                            id=item.get("id", f"arc_{subset}_{idx}"),
                            prompt=prompt_text,
                            choices=choices,
                            gold_index=gold_idx,
                            category=subset,
                            metadata={"subset": subset},
                        )
                    )
        return examples
