"""
BaseBenchmarkAdapter: Abstract Interface for Academic Knowledge and Reasoning Benchmarks.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from ..mcq_engine import MultipleChoiceExample


class BaseBenchmarkAdapter(ABC):
    """
    Standardized interface for benchmark adapters loading versioned datasets.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical name of the benchmark (e.g. 'mmlu', 'arc', 'hellaswag')."""
        pass

    @property
    @abstractmethod
    def version(self) -> str:
        """Version string of the benchmark dataset (e.g. '1.0.0')."""
        pass

    @abstractmethod
    def load_examples(
        self,
        split: str = "validation",
        data_dir: Optional[str] = None,
    ) -> List[MultipleChoiceExample]:
        """
        Load and format benchmark instances into MultipleChoiceExample objects.
        """
        pass

    @abstractmethod
    def get_category_mapping(self) -> Dict[str, str]:
        """
        Return mapping from individual sub-topics/tasks to high-level super-categories.
        """
        pass
