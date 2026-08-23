"""Production synthetic constraint dataset entry point.

The generator is deterministic and validator-gated. It produces exactly N
valid examples when enough unique valid specifications exist.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .generators import build_record, generate_specs
from .validator import ConstraintValidator


def generate_dataset(
    target: int = 5000,
    seed: int = 42,
    output_path: str | None = None,
) -> List[Dict[str, Any]]:
    if target <= 0:
        raise ValueError("target must be positive")

    validator = ConstraintValidator()
    specs = generate_specs(seed=seed)

    records: List[Dict[str, Any]] = []
    seen = set()

    for index, spec in enumerate(specs, start=1):
        record = build_record(spec, index)
        result = validator.validate_record(record)

        if not result.valid:
            continue

        canonical = json.dumps(record.messages, ensure_ascii=False, sort_keys=True)
        if canonical in seen:
            continue

        seen.add(canonical)
        records.append({
            "id": record.id,
            "messages": record.messages,
            "metadata": record.metadata,
        })

        if len(records) == target:
            break

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return records


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="output/sft/curated/synthetic_constraints.jsonl")
    args = parser.parse_args()

    records = generate_dataset(args.target, args.seed, args.output)
    print(f"Generated {len(records)} validated examples → {args.output}")
