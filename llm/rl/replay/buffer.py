"""
Experience replay buffer for Stage 4 Verifiable Reasoning RL.
"""

from collections import deque
import random
from typing import Any, Dict, List, Optional
from ..trajectory.trajectory import Trajectory


class ExperienceBuffer:
    """
    Circular replay buffer storing past trajectories for off-policy reuse or replay retention.
    """

    def __init__(self, capacity: int = 10000, seed: Optional[int] = None) -> None:
        self.capacity = capacity
        self.buffer: deque[Trajectory] = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.buffer)

    def add(self, trajectory: Trajectory) -> None:
        """
        Appends trajectory to replay buffer.
        """
        self.buffer.append(trajectory)

    def sample(self, batch_size: int, domain_balanced: bool = False) -> List[Trajectory]:
        """
        Samples a batch of trajectories from the buffer.
        """
        if len(self.buffer) == 0:
            return []

        k = min(batch_size, len(self.buffer))
        if not domain_balanced:
            return self.rng.sample(list(self.buffer), k=k)

        # Domain balanced sampling
        by_domain: Dict[str, List[Trajectory]] = {}
        for traj in self.buffer:
            by_domain.setdefault(traj.domain.lower(), []).append(traj)

        domains = [d for d in by_domain if by_domain[d]]
        if not domains:
            return self.rng.sample(list(self.buffer), k=k)

        sampled: List[Trajectory] = []
        for _ in range(k):
            chosen_domain = self.rng.choice(domains)
            sampled.append(self.rng.choice(by_domain[chosen_domain]))

        return sampled

    def state_dict(self) -> Dict[str, Any]:
        return {
            "capacity": self.capacity,
            "trajectories": [t.to_dict() for t in self.buffer],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.capacity = state.get("capacity", self.capacity)
        self.buffer = deque(maxlen=self.capacity)
        # Note: Trajectory summaries can be reloaded or restored
