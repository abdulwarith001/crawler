"""
Unit Test Suite for RL Dataset Compiler (4-Pillar Stage 4 Mixture).

Verifies:
1. Tool problem compilation from anneal trajectories.
2. Constraint problem compilation from Google IFEval benchmark.
3. Ratio balancing and mixture compilation across 4 pillars.
4. Compatibility with RLProblemDataset and deterministic verifiers.
"""

import os
import unittest

from cli.rl.data.build_rl_dataset import RLDatasetBuilder
from llm.rl.problems.dataset import RLProblemDataset
from llm.rl.verifiers.tools import ToolCallingVerifier
from llm.rl.verifiers.constraints import ConstraintVerifier


class TestRLDatasetBuilder(unittest.TestCase):
    def setUp(self):
        self.builder = RLDatasetBuilder(seed=42)

    def test_build_tool_problems(self):
        problems = self.builder.build_tool_problems(target_count=10)
        self.assertEqual(len(problems), 10)
        for p in problems:
            self.assertEqual(p.domain, "tools")
            self.assertIn("call_policy", p.verifier_config)
            self.assertIn("available_tools", p.verifier_config)

    def test_build_constraint_problems(self):
        problems = self.builder.build_constraint_problems(target_count=10)
        self.assertEqual(len(problems), 10)
        for p in problems:
            self.assertEqual(p.domain, "constraints")
            self.assertGreater(len(p.verifier_config), 0)

    def test_compile_mixture_distribution(self):
        total = 40
        problems = self.builder.compile_mixture(
            total_count=total,
            tools_ratio=0.35,
            constraints_ratio=0.25,
            coding_ratio=0.20,
            math_ratio=0.20,
        )
        self.assertEqual(len(problems), total)

        domain_counts = {}
        for p in problems:
            domain_counts[p.domain] = domain_counts.get(p.domain, 0) + 1

        self.assertEqual(domain_counts.get("tools"), 14)  # 35% of 40
        self.assertEqual(domain_counts.get("constraints"), 10)  # 25% of 40
        self.assertEqual(domain_counts.get("coding"), 8)  # 20% of 40
        self.assertEqual(domain_counts.get("mathematics"), 8)  # 20% of 40

    def test_compatibility_with_rl_problem_dataset(self):
        problems = self.builder.compile_mixture(total_count=20)
        dataset = RLProblemDataset(problems=problems)
        self.assertEqual(len(dataset), 20)
        sample = dataset[0]
        self.assertIsNotNone(sample.id)
        self.assertIsNotNone(sample.prompt)

    def test_ground_truth_tool_verification(self):
        """Verify extracted tool problems pass when evaluated against their ground truth."""
        verifier = ToolCallingVerifier()
        tool_probs = self.builder.build_tool_problems(target_count=5)
        for p in tool_probs:
            ground_truth = p.metadata.get("asst_ground_truth")
            if ground_truth:
                res = verifier.verify(p, ground_truth)
                self.assertTrue(res.passed)
                self.assertGreater(res.reward, 0.0)

    def test_yaml_config_loading(self):
        """Verify that YAML configuration drives weights and paths correctly."""
        cfg = {
            "target_examples": 20,
            "output_dir": "output/rl_test",
            "pillars": {
                "tools": {"weight": 0.50, "source_path": "output/custom_tools/anneal.jsonl"},
                "constraints": {"weight": 0.50, "cache_path": "output/rl/cache/ifeval.jsonl"},
                "coding": {"weight": 0.0},
                "mathematics": {"weight": 0.0},
            },
        }
        builder = RLDatasetBuilder(seed=42, config=cfg)
        problems = builder.compile_mixture(total_count=20)
        self.assertEqual(len(problems), 20)
        domain_counts = {}
        for p in problems:
            domain_counts[p.domain] = domain_counts.get(p.domain, 0) + 1

        self.assertEqual(domain_counts.get("tools"), 10)
        self.assertEqual(domain_counts.get("constraints"), 10)
        self.assertNotIn("coding", domain_counts)
        self.assertNotIn("mathematics", domain_counts)


if __name__ == "__main__":
    unittest.main()
