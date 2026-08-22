"""
Benchmark Adapters for Academic Multiple Choice & Knowledge Evaluations.
"""

from .arc import ARCAdapter
from .base_adapter import BaseBenchmarkAdapter
from .hellaswag import HellaSwagAdapter
from .mmlu import MMLUAdapter
from .openbookqa import OpenBookQAAdapter

BENCHMARK_REGISTRY = {
    "mmlu": MMLUAdapter,
    "arc": ARCAdapter,
    "hellaswag": HellaSwagAdapter,
    "openbookqa": OpenBookQAAdapter,
}

__all__ = [
    "BaseBenchmarkAdapter",
    "MMLUAdapter",
    "ARCAdapter",
    "HellaSwagAdapter",
    "OpenBookQAAdapter",
    "BENCHMARK_REGISTRY",
]
