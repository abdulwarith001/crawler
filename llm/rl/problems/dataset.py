"""
Problem dataset loader and problem bank management.
"""

import json
import os
from typing import Any, Dict, Iterator, List, Optional
from .base import Problem, Domain


class RLProblemDataset:
    """
    Dataset loader and container for RL problems.
    Supports loading from JSON or JSONL files.
    """

    def __init__(self, data_path: Optional[str] = None, problems: Optional[List[Problem]] = None) -> None:
        self.problems: List[Problem] = []
        if problems is not None:
            self.problems = list(problems)
        elif data_path is not None:
            self.load(data_path)

    def load(self, data_path: str) -> None:
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Problem file not found at: {data_path}")

        loaded: List[Problem] = []
        if data_path.endswith(".jsonl"):
            with open(data_path, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        if "problem_a" in record and "problem_b" in record:
                            loaded.append(Problem.from_dict(record["problem_a"]))
                            loaded.append(Problem.from_dict(record["problem_b"]))
                        else:
                            loaded.append(Problem.from_dict(record))
                    except Exception as e:
                        raise ValueError(f"Error parsing JSONL line {line_idx + 1} in {data_path}: {e}")
        elif data_path.endswith(".json"):
            with open(data_path, "r", encoding="utf-8") as f:
                content = json.load(f)
                if isinstance(content, list):
                    for item in content:
                        loaded.append(Problem.from_dict(item))
                elif isinstance(content, dict):
                    loaded.append(Problem.from_dict(content))
                else:
                    raise ValueError(f"Unexpected JSON format in {data_path}")
        else:
            raise ValueError(f"Unsupported file format for problem dataset: {data_path}")

        self.problems = loaded

    def __len__(self) -> int:
        return len(self.problems)

    def __getitem__(self, idx: int) -> Problem:
        return self.problems[idx]

    def __iter__(self) -> Iterator[Problem]:
        return iter(self.problems)

    def filter_by_domain(self, domain: str) -> "RLProblemDataset":
        filtered = [p for p in self.problems if p.domain.lower() == domain.lower()]
        return RLProblemDataset(problems=filtered)

    def filter_by_level(self, level: int) -> "RLProblemDataset":
        filtered = [p for p in self.problems if p.level == level]
        return RLProblemDataset(problems=filtered)

    def get_domains(self) -> List[str]:
        return sorted(list({p.domain for p in self.problems}))

    def get_levels(self) -> List[int]:
        return sorted(list({p.level for p in self.problems}))

    def save(self, output_path: str) -> None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        if output_path.endswith(".jsonl"):
            with open(output_path, "w", encoding="utf-8") as f:
                for p in self.problems:
                    f.write(json.dumps(p.to_dict()) + "\n")
        else:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump([p.to_dict() for p in self.problems], f, indent=2)
