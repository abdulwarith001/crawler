"""
Data Pipeline Package for 8-Stage Multi-Source Data Curation, Deduplication, Decontamination, and Sharding.
"""

from .config import (
    DataPipelineConfig,
    DataSourceConfig,
    DeduplicationSettings,
    DecontaminationSettings,
    ShardingSettings,
    TokenizerSettings,
)
from .decontaminator import BenchmarkDecontaminator
from .deduplicator import MinHash, PipelineDeduplicator
from .filters import (
    CodeQualityFilter,
    CompositeQualityFilter,
    MathQualityFilter,
    TextQualityFilter,
)
from .ingestor import ConcurrentPrefetchStream, HuggingFaceStreamIngestor, LocalCorpusIngestor
from .manifest import CorpusManifestGenerator
from .normalizer import DocumentNormalizer
from .sharder import DataPipelineOrchestrator, ShardWriter

__all__ = [
    "DataPipelineConfig",
    "DataSourceConfig",
    "TokenizerSettings",
    "ShardingSettings",
    "DeduplicationSettings",
    "DecontaminationSettings",
    "DocumentNormalizer",
    "CodeQualityFilter",
    "MathQualityFilter",
    "TextQualityFilter",
    "CompositeQualityFilter",
    "MinHash",
    "PipelineDeduplicator",
    "BenchmarkDecontaminator",
    "LocalCorpusIngestor",
    "HuggingFaceStreamIngestor",
    "ShardWriter",
    "DataPipelineOrchestrator",
    "CorpusManifestGenerator",
]
