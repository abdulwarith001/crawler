"""
DPO Data Models and Schema Contracts.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class DPOPreferencePair:
    """Standardized DPO preference pair data model."""
    prompt: str
    chosen: str
    rejected: str
    domain: str = "general"
    source: str = "custom"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DPOPreferencePair":
        return cls(
            prompt=data["prompt"],
            chosen=data["chosen"],
            rejected=data["rejected"],
            domain=data.get("domain", "general"),
            source=data.get("source", "custom"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class DPODatasetManifest:
    """Dataset manifest for Stage 3 DPO training sets."""
    dataset_name: str
    created_at: str
    total_pairs: int
    train_pairs: int
    val_pairs: int
    domains: Dict[str, int]
    sources: Dict[str, int]
    train_sha256: str
    val_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
