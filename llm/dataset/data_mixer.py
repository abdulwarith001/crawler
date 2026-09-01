"""
WeightedDataMixer module dynamically interleaving multiple streaming datasets according to target ratio weights.
"""

from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import numpy as np

try:
    import torch
    from torch.utils.data import IterableDataset
    HAS_TORCH = True
except ImportError:
    IterableDataset = object
    HAS_TORCH = False

from .exceptions import DatasetError


class WeightedDataMixer(IterableDataset):
    """
    Dynamic Multi-Source Weighted Streaming Data Mixer for Pre-Training.
    
    Responsibilities:
    - Combines independent domain streams (e.g. 50% Code, 25% Math, 20% Textbooks, 5% Multi-turn).
    - Dynamically samples samples according to configured probability distribution.
    - Preserves independent stream pointers and captures complete state for checkpoint resumption.
    """

    def __init__(
        self,
        sources: Dict[str, Tuple[Any, float]],
        seed: int = 42,
    ) -> None:
        """
        Initialize WeightedDataMixer.
        
        Args:
            sources: Dictionary mapping source_name -> (dataset_instance, weight_float).
                     Example: {
                         "code": (code_dataset, 0.50),
                         "math": (math_dataset, 0.25),
                         "web":  (web_dataset, 0.20),
                         "chat": (chat_dataset, 0.05),
                     }
            seed: Random seed for deterministic source sampling.
        """
        super().__init__()
        if not sources:
            raise DatasetError("WeightedDataMixer requires at least one data source")

        self.source_names: List[str] = list(sources.keys())
        self.datasets: List[Any] = [sources[name][0] for name in self.source_names]
        raw_weights = np.array([sources[name][1] for name in self.source_names], dtype=np.float64)

        if (raw_weights <= 0).any():
            raise DatasetError("All source weights in WeightedDataMixer must be > 0")

        # Normalize weights to sum to 1.0
        self.weights: np.ndarray = raw_weights / np.sum(raw_weights)
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.total_samples_yielded: int = 0
        self.source_counts: Dict[str, int] = {name: 0 for name in self.source_names}

    def __len__(self) -> int:
        """Return total estimated sequence samples across all source datasets."""
        total = 0
        for ds in self.datasets:
            if hasattr(ds, "__len__"):
                try:
                    total += len(ds)
                except Exception:
                    pass
        return total if total > 0 else 1000000

    @property
    def mixture_distribution(self) -> Dict[str, float]:
        """Return normalized percentage weight for each source."""
        return {name: round(float(w), 4) for name, w in zip(self.source_names, self.weights)}

    def state_dict(self) -> Dict[str, Any]:
        """Capture complete mixer state and sub-dataset states for checkpointing."""
        sub_states = {}
        for name, ds in zip(self.source_names, self.datasets):
            if hasattr(ds, "state_dict"):
                sub_states[name] = ds.state_dict()

        return {
            "total_samples_yielded": self.total_samples_yielded,
            "source_counts": dict(self.source_counts),
            "rng_state": self.rng.get_state(),
            "sub_datasets": sub_states,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore mixer state and all underlying dataset states from checkpoint."""
        self.total_samples_yielded = state.get("total_samples_yielded", 0)
        self.source_counts = state.get("source_counts", {name: 0 for name in self.source_names})
        if "rng_state" in state:
            self.rng.set_state(state["rng_state"])

        sub_states = state.get("sub_datasets", {})
        for name, ds in zip(self.source_names, self.datasets):
            if name in sub_states and hasattr(ds, "load_state_dict"):
                ds.load_state_dict(sub_states[name])

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Iteratively sample from streams according to target probability weights.
        """
        # Create active iterators for all underlying datasets
        iterators = [iter(ds) for ds in self.datasets]
        num_sources = len(self.source_names)

        while True:
            # Sample source index according to multinomial distribution
            chosen_idx = self.rng.choice(num_sources, p=self.weights)
            chosen_name = self.source_names[chosen_idx]

            try:
                sample = next(iterators[chosen_idx])
            except StopIteration:
                # Re-initialize iterator if finite dataset completed
                iterators[chosen_idx] = iter(self.datasets[chosen_idx])
                try:
                    sample = next(iterators[chosen_idx])
                except StopIteration:
                    break

            self.total_samples_yielded += 1
            self.source_counts[chosen_name] += 1
            yield sample
