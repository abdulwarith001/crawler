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

from .exceptions import DatasetError, DomainExhaustionError


class WeightedDataMixer(IterableDataset):
    """
    Dynamic Multi-Source Weighted Streaming Data Mixer for Pre-Training.
    
    Responsibilities:
    - Combines independent domain streams (e.g. Text, Code, Math).
    - Supports deterministic deficit-based quota sampling (zero random sampling variance).
    - Preserves canonical domain ordering for identical sequence scheduling across DDP ranks.
    - Enforces loud failure on premature domain exhaustion when allow_replay=False.
    - Preserves independent stream pointers and captures complete state for checkpoint resumption.
    """

    def __init__(
        self,
        sources: Dict[str, Tuple[Any, float]],
        seed: int = 42,
        deterministic_quota: bool = True,
        allow_replay: bool = False,
        total_samples: Optional[int] = None,
    ) -> None:
        """
        Initialize WeightedDataMixer.
        
        Args:
            sources: Dictionary mapping source_name -> (dataset_instance, weight_float).
                     Example: {
                         "text": (text_dataset, 0.5417),
                         "code": (code_dataset, 0.2917),
                         "math": (math_dataset, 0.1667),
                     }
            seed: Random seed for tie-breaking and probabilistic sampling fallback.
            deterministic_quota: If True, uses deficit-based pacing ensuring |actual - ideal| <= 1.0.
            allow_replay: If False, raises DomainExhaustionError if any domain runs dry prematurely.
            total_samples: Optional total planned sequence capacity across all domains.
        """
        super().__init__()
        if not sources:
            raise DatasetError("WeightedDataMixer requires at least one data source")

        # Canonical deterministic domain ordering across all ranks
        self.source_names: List[str] = sorted(sources.keys())
        self.canonical_map: Dict[str, int] = {name: i for i, name in enumerate(self.source_names)}
        self.datasets: List[Any] = [sources[name][0] for name in self.source_names]
        
        raw_weights = np.array([sources[name][1] for name in self.source_names], dtype=np.float64)
        if (raw_weights <= 0).any():
            raise DatasetError("All source weights in WeightedDataMixer must be > 0")

        # Normalize weights to sum to exactly 1.0
        self.weights: np.ndarray = raw_weights / np.sum(raw_weights)
        self.weight_map: Dict[str, float] = {name: float(w) for name, w in zip(self.source_names, self.weights)}

        self.seed = seed
        self.deterministic_quota = deterministic_quota
        self.allow_replay = allow_replay
        self.rng = np.random.RandomState(seed)

        self.total_samples_yielded: int = 0
        self.source_counts: Dict[str, int] = {name: 0 for name in self.source_names}
        self.repeated_counts: Dict[str, int] = {name: 0 for name in self.source_names}

        # Calculate or accept total planned capacity
        if total_samples is not None:
            self._total_expected_samples = total_samples
        else:
            total_est = 0
            for ds in self.datasets:
                if hasattr(ds, "__len__"):
                    try:
                        total_est += len(ds)
                    except Exception:
                        pass
            self._total_expected_samples = total_est if total_est > 0 else None

    def __len__(self) -> int:
        """Return total estimated sequence samples across all source datasets."""
        if self._total_expected_samples is not None and self._total_expected_samples > 0:
            return self._total_expected_samples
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

    def get_domain_stats(self) -> Dict[str, Dict[str, Any]]:
        """Return detailed per-domain token and replay telemetry."""
        stats = {}
        for name in self.source_names:
            unique = self.source_counts[name] - self.repeated_counts[name]
            stats[name] = {
                "total_samples": self.source_counts[name],
                "unique_samples": max(0, unique),
                "repeated_samples": self.repeated_counts[name],
                "target_weight": self.weight_map[name],
            }
        return stats

    def state_dict(self) -> Dict[str, Any]:
        """Capture complete mixer state and sub-dataset states for checkpointing."""
        sub_states = {}
        for name, ds in zip(self.source_names, self.datasets):
            if hasattr(ds, "state_dict"):
                sub_states[name] = ds.state_dict()

        return {
            "total_samples_yielded": self.total_samples_yielded,
            "source_counts": dict(self.source_counts),
            "repeated_counts": dict(self.repeated_counts),
            "deterministic_quota": self.deterministic_quota,
            "allow_replay": self.allow_replay,
            "rng_state": self.rng.get_state(),
            "sub_datasets": sub_states,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore mixer state and all underlying dataset states from checkpoint."""
        self.total_samples_yielded = state.get("total_samples_yielded", 0)
        self.source_counts = state.get("source_counts", {name: 0 for name in self.source_names})
        self.repeated_counts = state.get("repeated_counts", {name: 0 for name in self.source_names})
        if "deterministic_quota" in state:
            self.deterministic_quota = state["deterministic_quota"]
        if "allow_replay" in state:
            self.allow_replay = state["allow_replay"]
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
        iterators = [iter(ds) for ds in self.datasets]
        num_sources = len(self.source_names)
        completed_domains = set()

        while True:
            # Check if all domains have legitimately completed their finite quotas
            if self._total_expected_samples is not None and self.total_samples_yielded >= self._total_expected_samples:
                break

            if len(completed_domains) == num_sources:
                break

            # 1. Domain Selection: Deterministic Quota vs. Random Multinomial Sampling
            if self.deterministic_quota:
                # Deficit invariant: deficit_d = (total_samples * w_d) - actual_d
                # Canonical tie-breaking: prioritize domain with highest deficit,
                # breaking ties strictly by canonical domain index.
                def _deficit_key(idx: int) -> Tuple[float, int]:
                    name = self.source_names[idx]
                    ideal = self.total_samples_yielded * self.weights[idx]
                    actual = self.source_counts[name]
                    deficit = ideal - actual
                    # Sort key: highest deficit first (negated), then smallest canonical index
                    return (-round(deficit, 8), self.canonical_map[name])

                active_indices = [i for i in range(num_sources) if i not in completed_domains]
                if not active_indices:
                    break
                chosen_idx = min(active_indices, key=_deficit_key)
            else:
                chosen_idx = self.rng.choice(num_sources, p=self.weights)

            chosen_name = self.source_names[chosen_idx]

            # 2. Draw next sample from chosen domain iterator
            try:
                sample = next(iterators[chosen_idx])
            except StopIteration:
                completed_domains.add(chosen_idx)
                # Check if this is a premature exhaustion before total expected tokens
                is_premature = (
                    self._total_expected_samples is not None
                    and self.total_samples_yielded < (self._total_expected_samples - num_sources)
                )

                if not self.allow_replay:
                    if is_premature:
                        raise DomainExhaustionError(
                            f"\n❌ [PREMATURE DOMAIN EXHAUSTION ERROR]\n"
                            f"Domain '{chosen_name}' ran out of usable data prematurely!\n"
                            f"  • Domain samples consumed : {self.source_counts[chosen_name]:,}\n"
                            f"  • Global progress          : {self.total_samples_yielded:,} / {self._total_expected_samples:,} samples\n"
                            f"  • Target mixture weight    : {self.weight_map[chosen_name] * 100:.2f}%\n"
                            f"Replay is strictly forbidden (allow_replay=False).\n"
                            f"Halting training immediately to prevent data distribution skew."
                        )
                    else:
                        # Clean finish of this domain near epoch boundary
                        continue
                else:
                    # Replay enabled: log loud warning and loop iterator
                    print(
                        f"\n⚠️  [DOMAIN REPLAY WARNING] Domain '{chosen_name}' exhausted at sample "
                        f"{self.source_counts[chosen_name]:,}. Entering replay mode (allow_replay=True).\n",
                        flush=True,
                    )
                    iterators[chosen_idx] = iter(self.datasets[chosen_idx])
                    try:
                        sample = next(iterators[chosen_idx])
                        self.repeated_counts[chosen_name] += 1
                        completed_domains.discard(chosen_idx)
                    except StopIteration:
                        # Stream is truly empty (zero samples)
                        break

            self.total_samples_yielded += 1
            self.source_counts[chosen_name] += 1
            yield sample
