"""
Unit tests for ExperienceBuffer replay mechanism.
"""

import unittest
from llm.rl.trajectory.trajectory import Trajectory
from llm.rl.replay.buffer import ExperienceBuffer


class TestExperienceBuffer(unittest.TestCase):
    def setUp(self):
        self.buffer = ExperienceBuffer(capacity=3, seed=42)

    def test_buffer_capacity_eviction(self):
        t1 = Trajectory(problem_id="p1", domain="mathematics", level=1, total_reward=1.0)
        t2 = Trajectory(problem_id="p2", domain="coding", level=2, total_reward=0.0)
        t3 = Trajectory(problem_id="p3", domain="algorithms", level=3, total_reward=0.5)
        t4 = Trajectory(problem_id="p4", domain="mathematics", level=1, total_reward=1.0)

        self.buffer.add(t1)
        self.buffer.add(t2)
        self.buffer.add(t3)
        self.assertEqual(len(self.buffer), 3)

        # Adding 4th should evict t1
        self.buffer.add(t4)
        self.assertEqual(len(self.buffer), 3)
        ids = [t.problem_id for t in self.buffer.buffer]
        self.assertNotIn("p1", ids)
        self.assertIn("p4", ids)

    def test_buffer_sampling(self):
        t1 = Trajectory(problem_id="p1", domain="mathematics", level=1)
        t2 = Trajectory(problem_id="p2", domain="coding", level=1)
        self.buffer.add(t1)
        self.buffer.add(t2)

        sample = self.buffer.sample(batch_size=1)
        self.assertEqual(len(sample), 1)

        domain_sample = self.buffer.sample(batch_size=2, domain_balanced=True)
        self.assertEqual(len(domain_sample), 2)


if __name__ == "__main__":
    unittest.main()
