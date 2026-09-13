"""
MMLU Benchmark Adapter: Massive Multitask Language Understanding.

Evaluates 57 subjects across STEM, Humanities, Social Sciences, and Other.
"""

import json
import os
from typing import Any, Dict, List, Optional
from .base_adapter import BaseBenchmarkAdapter
from ..mcq_engine import MultipleChoiceExample


MMLU_SUPER_CATEGORIES = {
    # STEM
    "abstract_algebra": "STEM",
    "anatomy": "STEM",
    "astronomy": "STEM",
    "college_biology": "STEM",
    "college_chemistry": "STEM",
    "college_computer_science": "STEM",
    "college_mathematics": "STEM",
    "college_physics": "STEM",
    "computer_security": "STEM",
    "conceptual_physics": "STEM",
    "electrical_engineering": "STEM",
    "elementary_mathematics": "STEM",
    "high_school_biology": "STEM",
    "high_school_chemistry": "STEM",
    "high_school_computer_science": "STEM",
    "high_school_mathematics": "STEM",
    "high_school_physics": "STEM",
    "high_school_statistics": "STEM",
    "machine_learning": "STEM",
    # Humanities
    "formal_logic": "Humanities",
    "high_school_european_history": "Humanities",
    "high_school_us_history": "Humanities",
    "high_school_world_history": "Humanities",
    "international_law": "Humanities",
    "jurisprudence": "Humanities",
    "logical_fallacies": "Humanities",
    "moral_disputes": "Humanities",
    "moral_scenarios": "Humanities",
    "philosophy": "Humanities",
    "prehistory": "Humanities",
    "professional_law": "Humanities",
    "world_religions": "Humanities",
    # Social Sciences
    "econometrics": "Social Sciences",
    "high_school_geography": "Social Sciences",
    "high_school_government_and_politics": "Social Sciences",
    "high_school_macroeconomics": "Social Sciences",
    "high_school_microeconomics": "Social Sciences",
    "high_school_psychology": "Social Sciences",
    "human_sexuality": "Social Sciences",
    "professional_psychology": "Social Sciences",
    "public_relations": "Social Sciences",
    "security_studies": "Social Sciences",
    "sociology": "Social Sciences",
    "us_foreign_policy": "Social Sciences",
    # Other
    "business_ethics": "Other",
    "clinical_knowledge": "Other",
    "college_medicine": "Other",
    "global_facts": "Other",
    "human_aging": "Other",
    "management": "Other",
    "marketing": "Other",
    "medical_genetics": "Other",
    "miscellaneous": "Other",
    "nutrition": "Other",
    "professional_accounting": "Other",
    "professional_medicine": "Other",
    "virology": "Other",
}


class MMLUAdapter(BaseBenchmarkAdapter):
    """
    Adapter for MMLU Multiple-Choice Knowledge Benchmark.
    """

    @property
    def name(self) -> str:
        return "mmlu"

    @property
    def version(self) -> str:
        return "1.0.0"

    def get_category_mapping(self) -> Dict[str, str]:
        return MMLU_SUPER_CATEGORIES

    def load_examples(
        self,
        split: str = "validation",
        data_dir: Optional[str] = None,
    ) -> List[MultipleChoiceExample]:
        """
        Load MMLU examples from JSON or JSONL benchmark directory.
        """
        if data_dir and os.path.exists(data_dir):
            base_dir = data_dir
        else:
            candidates = [
                os.path.join("output", "benchmarks", "mmlu"),
                os.path.join("evaluations", "benchmarks", "mmlu"),
                os.path.join("evaluation", "benchmarks", "mmlu"),
            ]
            base_dir = next((c for c in candidates if os.path.exists(c)), candidates[0])
        split_file = os.path.join(base_dir, f"{split}.jsonl")
        if not os.path.exists(split_file) and os.path.exists(os.path.join(base_dir, "validation.jsonl")):
            split_file = os.path.join(base_dir, "validation.jsonl")
        alt_json = os.path.join(base_dir, f"{split}.json")

        examples: List[MultipleChoiceExample] = []

        if os.path.exists(split_file):
            with open(split_file, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f):
                    trimmed = line.trim() if hasattr(line, "trim") else line.strip()
                    if not trimmed:
                        continue
                    item = json.loads(trimmed)
                    subj = item.get("subject", "miscellaneous")
                    super_cat = MMLU_SUPER_CATEGORIES.get(subj, "Other")
                    
                    # Format standard MMLU prompt prefix: Question \nA) ...\nB) ...\nAnswer:
                    prompt_text = f"Question: {item['question']}\nAnswer:"
                    raw_choices = item["choices"]
                    # Add leading whitespace for base model subword tokenization
                    choices = [f" {c}" if not str(c).startswith(" ") else str(c) for c in raw_choices]
                    gold_idx = item["gold_index"] if isinstance(item["gold_index"], int) else ord(str(item["gold_index"]).upper()) - ord("A")

                    examples.append(
                        MultipleChoiceExample(
                            id=item.get("id", f"mmlu_{subj}_{line_idx}"),
                            prompt=prompt_text,
                            choices=choices,
                            gold_index=gold_idx,
                            category=super_cat,
                            metadata={"subject": subj},
                        )
                    )
        elif os.path.exists(alt_json):
            with open(alt_json, "r", encoding="utf-8") as f:
                data = json.load(f)
                items = data.get("examples", data) if isinstance(data, dict) else data
                for idx, item in enumerate(items):
                    subj = item.get("subject", "miscellaneous")
                    super_cat = MMLU_SUPER_CATEGORIES.get(subj, "Other")
                    prompt_text = f"Question: {item['question']}\nAnswer:"
                    choices = [f" {c}" if not str(c).startswith(" ") else str(c) for c in item["choices"]]
                    gold_idx = item["gold_index"] if isinstance(item["gold_index"], int) else ord(str(item["gold_index"]).upper()) - ord("A")
                    examples.append(
                        MultipleChoiceExample(
                            id=item.get("id", f"mmlu_{subj}_{idx}"),
                            prompt=prompt_text,
                            choices=choices,
                            gold_index=gold_idx,
                            category=super_cat,
                            metadata={"subject": subj},
                        )
                    )
        return examples
