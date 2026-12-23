"""
Data Models, Configuration Schemas, and Weighted Scoring Metrics for Post-SFT Evaluation.
"""

from dataclasses import asdict, dataclass, field
import datetime
import hashlib
import json
import os
from typing import Any, Dict, List, Optional
import yaml


# Mathematical weights corresponding to the commercial SFT training mixture pillars
PILLAR_WEIGHTS: Dict[str, float] = {
    "tools": 0.35,
    "conversation": 0.30,
    "code": 0.15,
    "reasoning": 0.12,
    "constraints": 0.08,
}


@dataclass
class GenerationConfig:
    temperature: float = 0.2
    top_p: float = 0.95
    max_new_tokens: int = 1024
    repetition_penalty: float = 1.05
    do_sample: bool = True


@dataclass
class SandboxConfig:
    timeout_seconds: float = 3.0
    max_memory_mb: int = 256


@dataclass
class SFTEvalConfig:
    checkpoint: str = "checkpoints/sft/nylon_v1_final.pt"
    base_checkpoint: Optional[str] = None
    tokenizer: str = "models/v3/tokenizer"
    output_dir: str = "evaluations/sft"
    suite: str = "all"
    limit: Optional[int] = None
    validation_data: Optional[str] = None
    held_out_tool_eval_path: Optional[str] = "output/sft/final/test.jsonl"
    held_out_tool_eval_limit: int = 25
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    device: str = "auto"
    dtype: str = "bfloat16"
    seed: int = 42
    config_hash: str = ""

    @classmethod
    def load(cls, config_path: str = "config/yaml/sft/sft_eval.yaml") -> "SFTEvalConfig":
        from llm.config.yaml_config import resolve_yaml_path
        config_path = resolve_yaml_path(config_path, subfolder="sft")
        if not os.path.exists(config_path):
            return cls()

        with open(config_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
            raw_data = yaml.safe_load(raw_text) or {}

        cfg_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16]

        gen_data = raw_data.get("generation", {})
        gen_cfg = GenerationConfig(
            temperature=float(gen_data.get("temperature", 0.2)),
            top_p=float(gen_data.get("top_p", 0.95)),
            max_new_tokens=int(gen_data.get("max_new_tokens", 1024)),
            repetition_penalty=float(gen_data.get("repetition_penalty", 1.05)),
            do_sample=bool(gen_data.get("do_sample", True)),
        )

        sb_data = raw_data.get("sandbox", {})
        sb_cfg = SandboxConfig(
            timeout_seconds=float(sb_data.get("timeout_seconds", 3.0)),
            max_memory_mb=int(sb_data.get("max_memory_mb", 256)),
        )

        return cls(
            checkpoint=str(raw_data.get("checkpoint", "checkpoints/sft/nylon_v1_final.pt")),
            base_checkpoint=raw_data.get("base_checkpoint"),
            tokenizer=str(raw_data.get("tokenizer", "models/v3/tokenizer")),
            output_dir=str(raw_data.get("output_dir", "evaluations/sft")),
            suite=str(raw_data.get("suite", "all")),
            limit=raw_data.get("limit"),
            validation_data=raw_data.get("validation_data"),
            held_out_tool_eval_path=raw_data.get("held_out_tool_eval_path", "output/sft/final/test.jsonl"),
            held_out_tool_eval_limit=int(raw_data.get("held_out_tool_eval_limit", 25)),
            generation=gen_cfg,
            sandbox=sb_cfg,
            device=str(raw_data.get("device", "auto")),
            dtype=str(raw_data.get("dtype", "bfloat16")),
            seed=int(raw_data.get("seed", 42)),
            config_hash=cfg_hash,
        )


@dataclass
class SuiteResult:
    suite_name: str
    total_evaluated: int
    passed_count: int
    score_pct: float
    metrics: Dict[str, Any] = field(default_factory=dict)
    failures: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationRunSummary:
    """
    Standardized multi-dimensional summary capturing 5-pillar capability,
    auxiliary safety, identity integrity, and regression tracking.
    """
    timestamp_utc: str
    checkpoint: str
    tokenizer: str
    capability_score_pct: float
    pillar_scores: Dict[str, float]
    safety_score_pct: float
    identity_integrity_pct: float
    suite_results: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_suites(
        cls,
        checkpoint: str,
        tokenizer: str,
        suite_results: Dict[str, SuiteResult],
    ) -> "EvaluationRunSummary":
        # Extract pillar scores
        pillar_scores = {
            "tools": suite_results.get("tools").score_pct if "tools" in suite_results else 0.0,
            "conversation": suite_results.get("conversation").score_pct if "conversation" in suite_results else 0.0,
            "code": suite_results.get("code").score_pct if "code" in suite_results else 0.0,
            "reasoning": suite_results.get("reasoning").score_pct if "reasoning" in suite_results else 0.0,
            "constraints": suite_results.get("constraints").score_pct if "constraints" in suite_results else 0.0,
        }

        # Calculate weighted capability score
        weighted_sum = sum(pillar_scores[p] * PILLAR_WEIGHTS[p] for p in PILLAR_WEIGHTS)
        total_weights = sum(PILLAR_WEIGHTS[p] for p in PILLAR_WEIGHTS if p in suite_results)
        norm_cap_score = (weighted_sum / total_weights) if total_weights > 0 else 0.0

        # Auxiliary scores
        safety_score = suite_results.get("safety").score_pct if "safety" in suite_results else 0.0
        persona_score = suite_results.get("persona").score_pct if "persona" in suite_results else 0.0

        return cls(
            timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            checkpoint=checkpoint,
            tokenizer=tokenizer,
            capability_score_pct=round(norm_cap_score, 2),
            pillar_scores=pillar_scores,
            safety_score_pct=round(safety_score, 2),
            identity_integrity_pct=round(persona_score, 2),
            suite_results={k: v.to_dict() for k, v in suite_results.items()},
        )
