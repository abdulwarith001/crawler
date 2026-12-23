"""
Configuration Loader & Validator for SFT Data Platform.
"""

from dataclasses import dataclass, field
import hashlib
import json
import os
from typing import Any, Dict, List, Optional
import yaml


@dataclass
class SourceConfig:
    name: str
    adapter: str = "messages"
    url: Optional[str] = None
    file_path: Optional[str] = None
    generator: Optional[str] = None
    format: str = "jsonl"
    max_quota: int = 25000
    pillar: str = "code"
    capabilities: List[str] = field(default_factory=list)
    dataset_revision: str = "main"


@dataclass
class PillarConfig:
    name: str
    weight: float
    sources: List[SourceConfig] = field(default_factory=list)


@dataclass
class NormalizeConfig:
    remove_redundant_boilerplate: bool = True
    preserve_natural_conversation: bool = True


@dataclass
class QualityConfig:
    min_prompt_chars: int = 10
    max_prompt_chars: int = 4096
    min_response_chars: int = 20
    max_response_chars: int = 8192
    max_total_chars: int = 12288
    max_repetition_ratio: float = 0.35
    min_quality_score: float = 0.50
    enforce_closed_code_fences: bool = True


@dataclass
class DedupConfig:
    scope: str = "global"
    exact_conversation: bool = True
    exact_prompt: bool = True
    near_duplicate_minhash: bool = True
    minhash_num_perm: int = 128
    jaccard_threshold: float = 0.85


@dataclass
class ContaminationConfig:
    enabled: bool = True
    methods: Dict[str, bool] = field(default_factory=lambda: {
        "exact_hash": True,
        "normalized_hash": True,
        "token_sequence": True,
        "ngram": True,
    })
    ngram_size: int = 13
    max_ngram_overlap: float = 0.70
    exclusion_manifests: List[str] = field(default_factory=list)


@dataclass
class ProvenanceConfig:
    enabled: bool = True
    require_source_id: bool = True
    require_source_record_id: bool = True
    require_pillar: bool = True
    require_transform_version: bool = True
    require_quality_score: bool = True
    require_dedup_status: bool = True
    require_contamination_status: bool = True


@dataclass
class ValidationConfig:
    enabled: bool = True
    require_nonempty_messages: bool = True
    require_valid_roles: bool = True
    require_assistant_response: bool = True
    reject_invalid_utf8: bool = True
    reject_empty_assistant: bool = True
    enforce_pillar_weights: bool = True
    enforce_source_quotas: bool = True
    enforce_contamination_zero: bool = True


@dataclass
class SFTDataPipelineConfig:
    version: str = "1.0.0"
    target_examples: int = 50000
    validation_split: float = 0.05
    test_split: float = 0.05
    seed: int = 42
    cache_dir: str = "output/sft/raw_cache"
    curated_dir: str = "output/sft/curated"
    output_dir: str = "output/sft/final"
    tokenizer_path: str = "models/v2/tokenizer"
    pillars: Dict[str, PillarConfig] = field(default_factory=dict)
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)
    contamination: ContaminationConfig = field(default_factory=ContaminationConfig)
    provenance: ProvenanceConfig = field(default_factory=ProvenanceConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    config_hash: str = ""

    @classmethod
    def load(cls, config_path: str = "config/yaml/sft/sft_data.yaml") -> "SFTDataPipelineConfig":
        from llm.config.yaml_config import resolve_yaml_path
        config_path = resolve_yaml_path(config_path, subfolder="sft")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"SFT Data config file '{config_path}' not found.")

        with open(config_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
            raw_data = yaml.safe_load(raw_text) or {}

        cfg_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16]

        pillars_dict: Dict[str, PillarConfig] = {}
        for p_name, p_data in raw_data.get("pillars", {}).items():
            sources_list: List[SourceConfig] = []
            for s_data in p_data.get("sources", []):
                sources_list.append(SourceConfig(
                    name=s_data["name"],
                    adapter=s_data.get("adapter", "messages"),
                    url=s_data.get("url"),
                    file_path=s_data.get("file_path") or s_data.get("path"),
                    generator=s_data.get("generator"),
                    format=s_data.get("format", "jsonl"),
                    max_quota=int(s_data.get("max_quota", 25000)),
                    pillar=s_data.get("pillar", p_name),
                    capabilities=s_data.get("capabilities", []),
                    dataset_revision=s_data.get("dataset_revision", "main"),
                ))

            pillars_dict[p_name] = PillarConfig(
                name=p_name,
                weight=float(p_data.get("weight", 0.25)),
                sources=sources_list,
            )

        norm_data = raw_data.get("normalize", {})
        normalize_cfg = NormalizeConfig(
            remove_redundant_boilerplate=bool(norm_data.get("remove_redundant_boilerplate", True)),
            preserve_natural_conversation=bool(norm_data.get("preserve_natural_conversation", True)),
        )

        q_data = raw_data.get("quality", {})
        quality_cfg = QualityConfig(
            min_prompt_chars=int(q_data.get("min_prompt_chars", 10)),
            max_prompt_chars=int(q_data.get("max_prompt_chars", 4096)),
            min_response_chars=int(q_data.get("min_response_chars", 20)),
            max_response_chars=int(q_data.get("max_response_chars", 8192)),
            max_total_chars=int(q_data.get("max_total_chars", 12288)),
            max_repetition_ratio=float(q_data.get("max_repetition_ratio", 0.35)),
            min_quality_score=float(q_data.get("min_quality_score", 0.50)),
            enforce_closed_code_fences=bool(q_data.get("enforce_closed_code_fences", True)),
        )

        d_data = raw_data.get("dedup", {})
        dedup_cfg = DedupConfig(
            scope=str(d_data.get("scope", "global")),
            exact_conversation=bool(d_data.get("exact_conversation", True)),
            exact_prompt=bool(d_data.get("exact_prompt", True)),
            near_duplicate_minhash=bool(d_data.get("near_duplicate_minhash", True)),
            minhash_num_perm=int(d_data.get("minhash_num_perm", 128)),
            jaccard_threshold=float(d_data.get("jaccard_threshold", 0.85)),
        )

        c_data = raw_data.get("contamination", {})
        methods_dict = c_data.get("methods")
        if not isinstance(methods_dict, dict):
            methods_dict = {
                "exact_hash": True,
                "normalized_hash": True,
                "token_sequence": True,
                "ngram": True,
            }
        contamination_cfg = ContaminationConfig(
            enabled=bool(c_data.get("enabled", True)),
            methods=methods_dict,
            ngram_size=int(c_data.get("ngram_size", 13)),
            max_ngram_overlap=float(c_data.get("max_ngram_overlap", 0.70)),
            exclusion_manifests=c_data.get("exclusion_manifests", []),
        )

        prov_data = raw_data.get("provenance", {})
        prov_cfg = ProvenanceConfig(
            enabled=bool(prov_data.get("enabled", True)),
            require_source_id=bool(prov_data.get("require_source_id", True)),
            require_source_record_id=bool(prov_data.get("require_source_record_id", True)),
            require_pillar=bool(prov_data.get("require_pillar", True)),
            require_transform_version=bool(prov_data.get("require_transform_version", True)),
            require_quality_score=bool(prov_data.get("require_quality_score", True)),
            require_dedup_status=bool(prov_data.get("require_dedup_status", True)),
            require_contamination_status=bool(prov_data.get("require_contamination_status", True)),
        )

        val_data = raw_data.get("validation", {})
        val_cfg = ValidationConfig(
            enabled=bool(val_data.get("enabled", True)),
            require_nonempty_messages=bool(val_data.get("require_nonempty_messages", True)),
            require_valid_roles=bool(val_data.get("require_valid_roles", True)),
            require_assistant_response=bool(val_data.get("require_assistant_response", True)),
            reject_invalid_utf8=bool(val_data.get("reject_invalid_utf8", True)),
            reject_empty_assistant=bool(val_data.get("reject_empty_assistant", True)),
            enforce_pillar_weights=bool(val_data.get("enforce_pillar_weights", True)),
            enforce_source_quotas=bool(val_data.get("enforce_source_quotas", True)),
            enforce_contamination_zero=bool(val_data.get("enforce_contamination_zero", True)),
        )

        return cls(
            version=str(raw_data.get("version", "1.0.0")),
            target_examples=int(raw_data.get("target_examples", 50000)),
            validation_split=float(raw_data.get("validation_split", 0.05)),
            test_split=float(raw_data.get("test_split", 0.05)),
            seed=int(raw_data.get("seed", 42)),
            cache_dir=str(raw_data.get("cache_dir", "output/sft/raw_cache")),
            curated_dir=str(raw_data.get("curated_dir", "output/sft/curated")),
            output_dir=str(raw_data.get("output_dir", "output/sft/final")),
            tokenizer_path=str(raw_data.get("tokenizer_path", "models/v2/tokenizer")),
            pillars=pillars_dict,
            normalize=normalize_cfg,
            quality=quality_cfg,
            dedup=dedup_cfg,
            contamination=contamination_cfg,
            provenance=prov_cfg,
            validation=val_cfg,
            config_hash=cfg_hash,
        )
