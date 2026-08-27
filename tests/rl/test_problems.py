"""
Unit tests for problem schema, dataset loaders, curriculum scheduler, and samplers.
"""

import json
import os
import tempfile
import unittest

from llm.rl.problems.base import Problem, Domain
from llm.rl.problems.dataset import RLProblemDataset
from llm.rl.problems.curriculum import CurriculumScheduler
from llm.rl.problems.sampler import ProblemSampler


class TestProblemsAndCurriculum(unittest.TestCase):
    def setUp(self):
        self.sample_problems = [
            Problem(id="m1", domain="mathematics", prompt="1+1", level=1, metadata={"ground_truth": "2"}),
            Problem(id="m2", domain="mathematics", prompt="2+2", level=2, metadata={"ground_truth": "4"}),
            Problem(id="c1", domain="coding", prompt="def f(): pass", level=1, metadata={"entry_point": "f"}),
            Problem(id="a1", domain="algorithms", prompt="def g(): pass", level=3, metadata={"entry_point": "g"}),
        ]

    def test_problem_serialization(self):
        p = self.sample_problems[0]
        d = p.to_dict()
        p_recon = Problem.from_dict(d)
        self.assertEqual(p.id, p_recon.id)
        self.assertEqual(p.domain, p_recon.domain)
        self.assertEqual(p.level, p_recon.level)
        self.assertEqual(p.metadata, p_recon.metadata)

    def test_dataset_filtering_and_saving(self):
        with tempfile.NamedTemporaryFile(suffix=".jsonl", mode="w+", delete=False) as f:
            for p in self.sample_problems:
                f.write(json.dumps(p.to_dict()) + "\n")
            temp_path = f.name

        try:
            ds = RLProblemDataset(temp_path)
            self.assertEqual(len(ds), 4)

            math_ds = ds.filter_by_domain("mathematics")
            self.assertEqual(len(math_ds), 2)

            lvl1_ds = ds.filter_by_level(1)
            self.assertEqual(len(lvl1_ds), 2)

            self.assertIn("mathematics", ds.get_domains())
            self.assertIn("coding", ds.get_domains())
            self.assertEqual(ds.get_levels(), [1, 2, 3])
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_curriculum_scheduler_progression(self):
        sched = CurriculumScheduler(
            strategy="adaptive",
            current_level=1,
            max_level=3,
            success_threshold=0.75,
            window_size=4,
        )
        self.assertEqual(sched.get_current_level(), 1)

        # 4 consecutive successes -> advance to level 2
        for _ in range(4):
            sched.record_outcome(passed=True)
        self.assertEqual(sched.get_current_level(), 2)

        # 4 consecutive successes -> advance to level 3 (max)
        for _ in range(4):
            sched.record_outcome(passed=True)
        self.assertEqual(sched.get_current_level(), 3)

        # Further successes stay at max level
        for _ in range(4):
            sched.record_outcome(passed=True)
        self.assertEqual(sched.get_current_level(), 3)

    def test_sampler_domain_balancing(self):
        ds = RLProblemDataset(problems=self.sample_problems)
        sampler = ProblemSampler(
            dataset=ds,
            strategy="domain_balanced",
            seed=42,
        )
        samples = [sampler.sample() for _ in range(50)]
        domains = {s.domain for s in samples}
        self.assertIn("mathematics", domains)
        self.assertIn("coding", domains)
        self.assertIn("algorithms", domains)


if __name__ == "__main__":
    unittest.main()
