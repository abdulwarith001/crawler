"""
Canonical Data Models for the SFT Data Platform.

Provides immutable representations for messages, provenance, structural metrics,
deduplication hashes, and final SFT sample entities.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Dict, List, Literal, Optional


PillarType = Literal["code", "reasoning", "conversation", "constraints", "tools"]
RoleType = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class SFTMessage:
    """A single turn in an SFT conversation."""
    role: RoleType
    content: str

    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class SFTProvenance:
    """Complete provenance and lineage metadata for an SFT sample."""
    source_name: str
    source_id: str
    source_dataset: str
    dataset_revision: str = "main"
    adapter_name: str = "generic"
    pipeline_version: str = "1.0.0"
    config_hash: str = ""
    transformations_applied: List[str] = field(default_factory=list)

    def record_transformation(self, name: str) -> None:
        if name not in self.transformations_applied:
            self.transformations_applied.append(name)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SFTStructuralMetrics:
    """Fast character- and structure-level metrics computed during curation."""
    prompt_char_len: int = 0
    response_char_len: int = 0
    total_char_len: int = 0
    turn_count: int = 0
    code_fence_count: int = 0
    has_code: bool = False
    repetition_ratio: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SFTSample:
    """
    Canonical SFT Sample representation.
    
    Guarantees deterministic identity based on content hash, full conversation
    provenance, structural metrics, and multi-turn message sequence.
    """
    id: str
    pillar: PillarType
    capabilities: List[str]
    messages: List[SFTMessage]
    provenance: SFTProvenance
    metrics: SFTStructuralMetrics = field(default_factory=SFTStructuralMetrics)
    quality_score: float = 1.0
    conversation_hash: str = ""
    prompt_hash: str = ""

    @classmethod
    def create(
        cls,
        source_name: str,
        source_id: str,
        pillar: PillarType,
        messages: List[SFTMessage],
        capabilities: Optional[List[str]] = None,
        source_dataset: str = "",
        dataset_revision: str = "main",
        adapter_name: str = "generic",
        config_hash: str = "",
    ) -> "SFTSample":
        """Factory method computing deterministic IDs and conversation hashes."""
        # Compute normalized full dialogue string for deterministic hashing
        canonical_str = "\n".join(f"{m.role}:{m.content.strip()}" for m in messages)
        conv_hash = hashlib.sha256(canonical_str.encode("utf-8")).hexdigest()

        # Compute prompt hash (system + user turns before first assistant)
        prompt_parts = [f"{m.role}:{m.content.strip()}" for m in messages if m.role in ("system", "user")]
        prompt_str = "\n".join(prompt_parts)
        prompt_hash = hashlib.sha256(prompt_str.encode("utf-8")).hexdigest()

        # Deterministic ID: {source}_{clean_source_id}_{short_hash}
        clean_sid = str(source_id).replace(" ", "_").replace("/", "_")[:32]
        sample_id = f"{source_name}_{clean_sid}_{conv_hash[:10]}"

        prov = SFTProvenance(
            source_name=source_name,
            source_id=str(source_id),
            source_dataset=source_dataset or source_name,
            dataset_revision=dataset_revision,
            adapter_name=adapter_name,
            config_hash=config_hash,
        )

        return cls(
            id=sample_id,
            pillar=pillar,
            capabilities=capabilities or [],
            messages=messages,
            provenance=prov,
            conversation_hash=conv_hash,
            prompt_hash=prompt_hash,
        )

    def to_training_dict(self) -> Dict[str, Any]:
        """Convert to standard canonical JSONL training record."""
        return {
            "id": self.id,
            "messages": [m.to_dict() for m in self.messages],
        }

    def to_audit_dict(self) -> Dict[str, Any]:
        """Convert to complete audit record including provenance & metrics."""
        return {
            "id": self.id,
            "pillar": self.pillar,
            "capabilities": self.capabilities,
            "messages": [m.to_dict() for m in self.messages],
            "provenance": self.provenance.to_dict(),
            "metrics": self.metrics.to_dict(),
            "quality_score": self.quality_score,
            "conversation_hash": self.conversation_hash,
            "prompt_hash": self.prompt_hash,
        }

    @classmethod
    def from_audit_dict(cls, data: Dict[str, Any]) -> "SFTSample":
        """Deserialize from audit dictionary."""
        msgs = [SFTMessage(role=m["role"], content=m["content"]) for m in data.get("messages", [])]
        prov_dict = data.get("provenance", {})
        prov = SFTProvenance(
            source_name=prov_dict.get("source_name", ""),
            source_id=prov_dict.get("source_id", ""),
            source_dataset=prov_dict.get("source_dataset", ""),
            dataset_revision=prov_dict.get("dataset_revision", "main"),
            adapter_name=prov_dict.get("adapter_name", "generic"),
            pipeline_version=prov_dict.get("pipeline_version", "1.0.0"),
            config_hash=prov_dict.get("config_hash", ""),
            transformations_applied=prov_dict.get("transformations_applied", []),
        )
        metrics_dict = data.get("metrics", {})
        metrics = SFTStructuralMetrics(
            prompt_char_len=metrics_dict.get("prompt_char_len", 0),
            response_char_len=metrics_dict.get("response_char_len", 0),
            total_char_len=metrics_dict.get("total_char_len", 0),
            turn_count=metrics_dict.get("turn_count", 0),
            code_fence_count=metrics_dict.get("code_fence_count", 0),
            has_code=metrics_dict.get("has_code", False),
            repetition_ratio=metrics_dict.get("repetition_ratio", 0.0),
        )
        return cls(
            id=data["id"],
            pillar=data["pillar"],
            capabilities=data.get("capabilities", []),
            messages=msgs,
            provenance=prov,
            metrics=metrics,
            quality_score=data.get("quality_score", 1.0),
            conversation_hash=data.get("conversation_hash", ""),
            prompt_hash=data.get("prompt_hash", ""),
        )
