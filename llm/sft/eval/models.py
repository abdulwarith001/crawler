"""
Data Models and Configuration Schemas for Post-SFT Evaluation.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from typing import Any, Dict, List, Optional
import yaml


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
    tokenizer: str = "models/v2/tokenizer"
    output_dir: str = "output/sft/evaluations"
    suite: str = "all"
    limit: Optional[int] = None
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    device: str = "auto"
    dtype: str = "bfloat16"
    seed: int = 42
    config_hash: str = ""

    @classmethod
    def load(cls, config_path: str = "config/yaml/sft_eval.yaml") -> "SFTEvalConfig":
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
            tokenizer=str(raw_data.get("tokenizer", "models/v2/tokenizer")),
            output_dir=str(raw_data.get("output_dir", "output/sft/evaluations")),
            suite=str(raw_data.get("suite", "all")),
            limit=raw_data.get("limit"),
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
