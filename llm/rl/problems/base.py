"""
Problem definitions and interfaces for Verifiable Reasoning RL.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Domain(str, Enum):
    MATHEMATICS = "mathematics"
    CODING = "coding"
    ALGORITHMS = "algorithms"
    TOOLS = "tools"
    CONSTRAINTS = "constraints"
    CHAT = "chat"


@dataclass
class Problem:
    """
    Standardized problem container for verifiable RL.
    """
    id: str
    domain: str  # mathematics, coding, algorithms
    prompt: str
    level: int = 1  # 1 (easy), 2 (medium), 3 (hard)
    metadata: Dict[str, Any] = field(default_factory=dict)
    verifier_config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "domain": self.domain,
            "prompt": self.prompt,
            "level": self.level,
            "metadata": self.metadata,
            "verifier_config": self.verifier_config,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Problem":
        return cls(
            id=str(data["id"]),
            domain=str(data["domain"]).lower(),
            prompt=str(data["prompt"]),
            level=int(data.get("level", 1)),
            metadata=dict(data.get("metadata", {})),
            verifier_config=dict(data.get("verifier_config", {})),
        )
