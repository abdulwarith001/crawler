"""
Configuration parser and validator for synthetic tool data generation.
"""

from dataclasses import dataclass, field
import os
from typing import Any, Dict, List, Optional
import yaml


@dataclass
class GenerationBudgetConfig:
    target_tokens: int = 500_000_000
    minimum_tokens: int = 350_000_000
    max_trajectory_tokens: int = 4096
    max_attempts_per_sample: int = 3
    tokenizer_path: str = "models/v3/tokenizer"
    random_seed: int = 42


@dataclass
class LLMClientConfig:
    backend: str = "ollama"
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5:7b"
    timeout_seconds: int = 60
    max_retries: int = 3
    temperatures: Dict[str, float] = field(
        default_factory=lambda: {
            "user_synthesis": 0.8,
            "tool_call": 0.1,
            "final_response": 0.5,
        }
    )

    def get_temperature(self, phase: str) -> float:
        return self.temperatures.get(phase, 0.7)


@dataclass
class StructuralSplitsConfig:
    held_out_domains: List[str] = field(default_factory=lambda: ["analytics"])
    held_out_tools: List[str] = field(default_factory=lambda: ["revoke_api_key", "void_invoice"])
    split_ratios: Dict[str, float] = field(
        default_factory=lambda: {"anneal": 0.70, "sft": 0.20, "eval": 0.10}
    )


@dataclass
class ScenariosConfig:
    target_distribution: Dict[str, float] = field(
        default_factory=lambda: {
            "single_call": 0.35,
            "sequential_chain": 0.25,
            "parallel_calls": 0.10,
            "failure_recovery": 0.15,
            "hard_negative": 0.10,
            "clarification": 0.05,
        }
    )


@dataclass
class QualityGatesConfig:
    strict_schema: bool = True
    strict_dag_provenance: bool = True
    truthfulness_check: bool = True
    context_aware_slop_filter: bool = True


@dataclass
class OutputConfig:
    output_dir: str = "output/custom_tools"
    quarantine_dir: str = "output/custom_tools/quarantine"
    manifest_path: str = "output/custom_tools/manifest.json"


@dataclass
class SyntheticToolConfig:
    generation: GenerationBudgetConfig = field(default_factory=GenerationBudgetConfig)
    llm_client: LLMClientConfig = field(default_factory=LLMClientConfig)
    structural_splits: StructuralSplitsConfig = field(default_factory=StructuralSplitsConfig)
    scenarios: ScenariosConfig = field(default_factory=ScenariosConfig)
    quality_gates: QualityGatesConfig = field(default_factory=QualityGatesConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "SyntheticToolConfig":
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"Configuration file not found at '{yaml_path}'")

        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        gen_d = data.get("generation", {})
        gen_cfg = GenerationBudgetConfig(
            target_tokens=int(gen_d.get("target_tokens", 500_000_000)),
            minimum_tokens=int(gen_d.get("minimum_tokens", 350_000_000)),
            max_trajectory_tokens=int(gen_d.get("max_trajectory_tokens", 4096)),
            max_attempts_per_sample=int(gen_d.get("max_attempts_per_sample", 3)),
            tokenizer_path=str(gen_d.get("tokenizer_path", "models/v3/tokenizer")),
            random_seed=int(gen_d.get("random_seed", 42)),
        )

        client_d = data.get("llm_client", {})
        client_cfg = LLMClientConfig(
            backend=str(client_d.get("backend", "ollama")),
            base_url=str(client_d.get("base_url", "http://localhost:11434/v1")),
            model=str(client_d.get("model", "qwen2.5:7b")),
            timeout_seconds=int(client_d.get("timeout_seconds", 60)),
            max_retries=int(client_d.get("max_retries", 3)),
            temperatures=client_d.get(
                "temperatures",
                {"user_synthesis": 0.8, "tool_call": 0.1, "final_response": 0.5},
            ),
        )

        splits_d = data.get("structural_splits", {})
        splits_cfg = StructuralSplitsConfig(
            held_out_domains=splits_d.get("held_out_domains", ["analytics"]),
            held_out_tools=splits_d.get("held_out_tools", ["revoke_api_key", "void_invoice"]),
            split_ratios=splits_d.get(
                "split_ratios", {"anneal": 0.70, "sft": 0.20, "eval": 0.10}
            ),
        )

        scen_d = data.get("scenarios", {})
        scen_cfg = ScenariosConfig(
            target_distribution=scen_d.get(
                "target_distribution",
                {
                    "single_call": 0.35,
                    "sequential_chain": 0.25,
                    "parallel_calls": 0.10,
                    "failure_recovery": 0.15,
                    "hard_negative": 0.10,
                    "clarification": 0.05,
                },
            )
        )

        qg_d = data.get("quality_gates", {})
        qg_cfg = QualityGatesConfig(
            strict_schema=bool(qg_d.get("strict_schema", True)),
            strict_dag_provenance=bool(qg_d.get("strict_dag_provenance", True)),
            truthfulness_check=bool(qg_d.get("truthfulness_check", True)),
            context_aware_slop_filter=bool(qg_d.get("context_aware_slop_filter", True)),
        )

        out_d = data.get("output", {})
        out_cfg = OutputConfig(
            output_dir=str(out_d.get("output_dir", "output/custom_tools")),
            quarantine_dir=str(out_d.get("quarantine_dir", "output/custom_tools/quarantine")),
            manifest_path=str(out_d.get("manifest_path", "output/custom_tools/manifest.json")),
        )

        return cls(
            generation=gen_cfg,
            llm_client=client_cfg,
            structural_splits=splits_cfg,
            scenarios=scen_cfg,
            quality_gates=qg_cfg,
            output=out_cfg,
        )
