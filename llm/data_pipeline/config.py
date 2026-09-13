"""
Data Pipeline Configuration Schema for loading and validating declarative YAML data pipeline files.
"""

from dataclasses import dataclass, field
import os
from typing import Any, Dict, List, Optional
import yaml


@dataclass
class CorpusSettings:
    name: str = "v3_foundation_corpus"
    target_tokens: int = 500_000_000_000
    min_tokens_required: int = 100_000_000_000


@dataclass
class TokenizerSettings:
    path: str = "models/v3/tokenizer"
    vocab_size: int = 65536
    dtype: str = "uint16"
    special_tokens: List[str] = field(
        default_factory=lambda: ["<pad>", "<unk>", "<bos>", "<eos>", "<think>", "</think>", "<solution>", "</solution>"]
    )
    split_digits: bool = True
    code_indentation_runs: bool = True


@dataclass
class PrefetchSettings:
    max_memory_mb: int = 8192
    max_docs: int = 25000
    num_workers: int = 32


@dataclass
class ShardingSettings:
    tokens_per_shard: int = 50000000
    max_shards: Optional[int] = None
    output_base_dir: str = "data/shards"
    num_workers: int = 8


@dataclass
class DeduplicationSettings:
    exact_hash: bool = True
    minhash_lsh: bool = True
    minhash_threshold: float = 0.85
    shingle_size: int = 5
    num_perm: int = 64


@dataclass
class DecontaminationSettings:
    check_contamination: bool = True
    n_gram_size: int = 13
    benchmark_sets: List[str] = field(
        default_factory=lambda: [
            "openai/openai_humaneval",
            "google-research-datasets/mbpp",
            "openai/gsm8k",
        ]
    )


@dataclass
class SplitSettings:
    train: float = 0.98
    val: float = 0.01
    test: float = 0.01


@dataclass
class QualityPolicySettings:
    never_pad_with_low_quality_data: bool = True
    allow_underfill: bool = True
    report_actual_tokens: bool = True


@dataclass
class SubSourceConfig:
    name: str
    type: str = "hf_stream"  # "local", "hf_stream", "hf_dataset"
    dataset_name: Optional[str] = None
    subset: Optional[str] = None
    input_path: Optional[str] = None
    split: Optional[str] = None
    weight: float = 1.0
    filters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DataSourceConfig:
    name: str
    type: str  # "local", "hf_stream", "hf_dataset", "composite"
    domain: str  # "code", "math", "text", "african_data", "general"
    mixture_weight: float = 1.0
    input_path: Optional[str] = None
    fallback_dataset_name: Optional[str] = None
    dataset_name: Optional[str] = None
    subset: Optional[str] = None
    languages: List[str] = field(default_factory=list)
    upsample_factor: float = 1.0
    sub_sources: List[SubSourceConfig] = field(default_factory=list)
    filters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DataPipelineConfig:
    """
    Master configuration schema for the 8-Stage Data Curation & Sharding Engine.
    """
    corpus: CorpusSettings = field(default_factory=CorpusSettings)
    quality_policy: QualityPolicySettings = field(default_factory=QualityPolicySettings)
    split: SplitSettings = field(default_factory=SplitSettings)
    tokenizer: TokenizerSettings = field(default_factory=TokenizerSettings)
    prefetch: PrefetchSettings = field(default_factory=PrefetchSettings)
    sharding: ShardingSettings = field(default_factory=ShardingSettings)
    deduplication: DeduplicationSettings = field(default_factory=DeduplicationSettings)
    decontamination: DecontaminationSettings = field(default_factory=DecontaminationSettings)
    sources: Dict[str, DataSourceConfig] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "DataPipelineConfig":
        """
        Load and validate DataPipelineConfig from a YAML configuration file.
        
        Args:
            yaml_path: Absolute or relative path to data_pipeline.yaml.
            
        Returns:
            Validated DataPipelineConfig instance.
        """
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"Data pipeline YAML configuration not found at '{yaml_path}'")

        with open(yaml_path, "r", encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f) or {}

        # 0. Parse Corpus Settings
        corpus_dict = raw_cfg.get("corpus", {})
        corpus_settings = CorpusSettings(
            name=corpus_dict.get("name", "v3_foundation_corpus"),
            target_tokens=int(corpus_dict.get("target_tokens", 500_000_000_000)),
            min_tokens_required=int(corpus_dict.get("min_tokens_required", 100_000_000_000)),
        )

        # 0b. Parse Quality Policy Settings
        qp_dict = raw_cfg.get("quality_policy", {})
        quality_policy_settings = QualityPolicySettings(
            never_pad_with_low_quality_data=qp_dict.get("never_pad_with_low_quality_data", True),
            allow_underfill=qp_dict.get("allow_underfill", True),
            report_actual_tokens=qp_dict.get("report_actual_tokens", True),
        )

        # 0c. Parse Split Settings (Train / Val / Test)
        split_dict = raw_cfg.get("split", {})
        split_settings = SplitSettings(
            train=float(split_dict.get("train", 0.98)),
            val=float(split_dict.get("val", 0.01)),
            test=float(split_dict.get("test", 0.01)),
        )

        # 1. Parse Tokenizer Settings
        tok_dict = raw_cfg.get("tokenizer", {})
        tokenizer_settings = TokenizerSettings(
            path=tok_dict.get("path", "models/v3/tokenizer"),
            vocab_size=tok_dict.get("vocab_size", 65536),
            dtype=tok_dict.get("dtype", "uint32"),
            special_tokens=tok_dict.get(
                "special_tokens", ["<pad>", "<unk>", "<bos>", "<eos>", "<think>", "</think>", "<solution>", "</solution>"]
            ),
            split_digits=tok_dict.get("split_digits", True),
            code_indentation_runs=tok_dict.get("code_indentation_runs", True),
        )

        # 1b. Parse Prefetch Settings
        prefetch_dict = raw_cfg.get("prefetch", {})
        prefetch_settings = PrefetchSettings(
            max_memory_mb=prefetch_dict.get("max_memory_mb", 8192),
            max_docs=prefetch_dict.get("max_docs", 25000),
            num_workers=prefetch_dict.get("num_workers", 32),
        )

        # 2. Parse Sharding Settings
        shard_dict = raw_cfg.get("sharding", {})
        sharding_settings = ShardingSettings(
            tokens_per_shard=shard_dict.get("tokens_per_shard", 50000000),
            max_shards=shard_dict.get("max_shards"),
            output_base_dir=shard_dict.get("output_base_dir", "data/shards"),
            num_workers=shard_dict.get("num_workers", 8),
        )

        # 3. Parse Deduplication Settings
        dedup_dict = raw_cfg.get("deduplication", {})
        dedup_settings = DeduplicationSettings(
            exact_hash=dedup_dict.get("exact_hash", True),
            minhash_lsh=dedup_dict.get("minhash_lsh", True),
            minhash_threshold=dedup_dict.get("minhash_threshold", 0.85),
            shingle_size=dedup_dict.get("shingle_size", 5),
            num_perm=dedup_dict.get("num_perm", 64),
        )

        # 4. Parse Decontamination Settings
        decontam_dict = raw_cfg.get("decontamination", {})
        decontam_settings = DecontaminationSettings(
            check_contamination=decontam_dict.get("check_contamination", True),
            n_gram_size=decontam_dict.get("n_gram_size", 13),
            benchmark_sets=decontam_dict.get(
                "benchmark_sets",
                ["openai/openai_humaneval", "google-research-datasets/mbpp", "openai/gsm8k"],
            ),
        )

        # 5. Parse Data Sources
        raw_sources = raw_cfg.get("sources", {})
        sources = {}
        for s_name, s_data in raw_sources.items():
            # Parse sub-sources if configured
            sub_sources_list = []
            for sub_d in s_data.get("sub_sources", []):
                sub_sources_list.append(
                    SubSourceConfig(
                        name=sub_d.get("name", "subsource"),
                        type=sub_d.get("type", "hf_stream"),
                        dataset_name=sub_d.get("dataset") or sub_d.get("dataset_name"),
                        subset=sub_d.get("subset"),
                        input_path=sub_d.get("input_path"),
                        split=sub_d.get("split"),
                        weight=float(sub_d.get("weight", 1.0)),
                        filters=sub_d.get("filters", {}),
                    )
                )

            sources[s_name] = DataSourceConfig(
                name=s_name,
                type=s_data.get("type", "composite" if sub_sources_list else "local"),
                domain=s_data.get("domain", "text"),
                mixture_weight=float(s_data.get("mixture_weight", 1.0)),
                input_path=s_data.get("input_path"),
                fallback_dataset_name=s_data.get("fallback_dataset_name"),
                dataset_name=s_data.get("dataset_name"),
                subset=s_data.get("subset"),
                languages=s_data.get("languages", []),
                upsample_factor=float(s_data.get("upsample_factor", 1.0)),
                sub_sources=sub_sources_list,
                filters=s_data.get("filters", {}),
            )

        return cls(
            corpus=corpus_settings,
            quality_policy=quality_policy_settings,
            split=split_settings,
            tokenizer=tokenizer_settings,
            prefetch=prefetch_settings,
            sharding=sharding_settings,
            deduplication=dedup_settings,
            decontamination=decontam_settings,
            sources=sources,
        )
