"""
Permanent Synthetic Constraints & Schema Dataset.

Uses the validator-gated deterministic synthetic generator to provide thousands
of verified, structured constraint examples.
"""

from typing import Any, Dict, List
from llm.sft.data.constraints.synthetic_constraints import generate_dataset

# Dynamically generate 4,500 validated deterministic constraint examples
SYNTHETIC_CONSTRAINTS_SAMPLES: List[Dict[str, Any]] = generate_dataset(target=4500, seed=42)
