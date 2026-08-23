from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ConstraintSpec:
    category: str
    task: str
    system: Optional[str]
    user: str
    expected: Any
    output_format: str
    constraints: Dict[str, Any] = field(default_factory=dict)
    difficulty: str = "medium"
    seed_id: str = ""


@dataclass
class ValidationResult:
    valid: bool
    errors: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExampleRecord:
    id: str
    messages: List[Dict[str, str]]
    metadata: Dict[str, Any]
