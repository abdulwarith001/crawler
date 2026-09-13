"""
HellaSwag Benchmark Adapter: Commonsense NLI Activity Completion.
"""

import json
import os
from typing import Any, Dict, List, Optional
from .base_adapter import BaseBenchmarkAdapter
from ..mcq_engine import MultipleChoiceExample


class HellaSwagAdapter(BaseBenchmarkAdapter):
    """
    Adapter for HellaSwag Commonsense Reasoning Benchmark.
    """

    @property
    def name(self) -> str:
        return "hellaswag"

    @property
    def version(self) -> str:
        return "1.0.0"

    def get_category_mapping(self) -> Dict[str, str]:
        return {"activity": "Commonsense Activity"}

    def load_examples(
        self,
        split: str = "validation",
        data_dir: Optional[str] = None,
    ) -> List[MultipleChoiceExample]:
        if data_dir and os.path.exists(data_dir):
            base_dir = data_dir
        else:
            candidates = [
                os.path.join("output", "benchmarks", "hellaswag"),
                os.path.join("evaluations", "benchmarks", "hellaswag"),
                os.path.join("evaluation", "benchmarks", "hellaswag"),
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
                    ctx = item.get("ctx", item.get("context", item.get("prompt", "")))
                    raw_endings = item.get("endings", item.get("choices", []))
                    endings = [f" {e}" if not str(e).startswith(" ") else str(e) for e in raw_endings]
                    gold_idx = int(item["label"]) if "label" in item else int(item.get("gold_index", 0))

                    examples.append(
                        MultipleChoiceExample(
                            id=item.get("id", f"hellaswag_{idx}"),
                            prompt=ctx,
                            choices=endings,
                            gold_index=gold_idx,
                            category=item.get("activity_label", "activity"),
                            metadata={"activity_label": item.get("activity_label", "")},
                        )
                    )
        elif os.path.exists(alt_json):
            with open(alt_json, "r", encoding="utf-8") as f:
                items = json.load(f)
                for idx, item in enumerate(items):
                    ctx = item.get("ctx", item.get("context", item.get("prompt", "")))
                    endings = [f" {e}" if not str(e).startswith(" ") else str(e) for e in item["endings"]]
                    gold_idx = int(item["label"]) if "label" in item else int(item.get("gold_index", 0))
                    examples.append(
                        MultipleChoiceExample(
                            id=item.get("id", f"hellaswag_{idx}"),
                            prompt=ctx,
                            choices=endings,
                            gold_index=gold_idx,
                            category=item.get("activity_label", "activity"),
                            metadata={"activity_label": item.get("activity_label", "")},
                        )
                    )
        return examples
