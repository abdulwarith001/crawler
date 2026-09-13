"""
OpenBookQA Benchmark Adapter: Elementary Science Open-Book Question Answering.
"""

import json
import os
from typing import Any, Dict, List, Optional
from .base_adapter import BaseBenchmarkAdapter
from ..mcq_engine import MultipleChoiceExample


class OpenBookQAAdapter(BaseBenchmarkAdapter):
    """
    Adapter for OpenBookQA Elementary Science Question Answering.
    """

    @property
    def name(self) -> str:
        return "openbookqa"

    @property
    def version(self) -> str:
        return "1.0.0"

    def get_category_mapping(self) -> Dict[str, str]:
        return {"science": "Elementary Science"}

    def load_examples(
        self,
        split: str = "validation",
        data_dir: Optional[str] = None,
    ) -> List[MultipleChoiceExample]:
        if data_dir and os.path.exists(data_dir):
            base_dir = data_dir
        else:
            candidates = [
                os.path.join("output", "benchmarks", "openbookqa"),
                os.path.join("evaluations", "benchmarks", "openbookqa"),
                os.path.join("evaluation", "benchmarks", "openbookqa"),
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
                    question_text = item.get("question", item.get("prompt", ""))
                    prompt_text = f"Question: {question_text}\nAnswer:"
                    raw_choices = item.get("choices", [])
                    choices = [f" {c}" if not str(c).startswith(" ") else str(c) for c in raw_choices]
                    gold_key = str(item.get("gold_index", item.get("answerKey", 0))).strip()
                    gold_idx = int(gold_key) if gold_key.isdigit() else ord(gold_key.upper()) - ord("A")

                    examples.append(
                        MultipleChoiceExample(
                            id=item.get("id", f"obqa_{idx}"),
                            prompt=prompt_text,
                            choices=choices,
                            gold_index=gold_idx,
                            category="science",
                            metadata={},
                        )
                    )
        elif os.path.exists(alt_json):
            with open(alt_json, "r", encoding="utf-8") as f:
                items = json.load(f)
                for idx, item in enumerate(items):
                    prompt_text = f"Question: {item['question']}\nAnswer:"
                    choices = [f" {c}" if not str(c).startswith(" ") else str(c) for c in item["choices"]]
                    gold_key = str(item.get("gold_index", item.get("answerKey", 0))).strip()
                    gold_idx = int(gold_key) if gold_key.isdigit() else ord(gold_key.upper()) - ord("A")
                    examples.append(
                        MultipleChoiceExample(
                            id=item.get("id", f"obqa_{idx}"),
                            prompt=prompt_text,
                            choices=choices,
                            gold_index=gold_idx,
                            category="science",
                            metadata={},
                        )
                    )
        return examples
