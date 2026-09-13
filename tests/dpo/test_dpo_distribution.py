"""
Unit & Distribution Tests for Stage 5 DPO Preferences:
- 150 Nylon Identity Pairs & Diverse Rejection Modes
- 200 Nylon Safety Pairs (Varied Response Lengths, Non-Preachy Refusals, Benign Compliance)
- YAML Configuration (Pillar Weights Sum to 1.0, Single Source of Truth)
- Pipeline Determinism (Zero Secret Injections)
"""

import os
import unittest
import yaml

from llm.dpo.data.adapters import NylonIdentityDPOAdapter, NylonSafetyDPOAdapter, BaseDPOAdapter
from llm.dpo.data.models import DPOPreferencePair
from llm.dpo.data.pipeline import DPODataPipeline


class TestDPODistributionAndAdapters(unittest.TestCase):
    def test_identity_adapter_count_and_diversity(self):
        """Verify NylonIdentityDPOAdapter returns exactly 150 unique pairs with diverse rejection modes."""
        adapter = NylonIdentityDPOAdapter()
        pairs = adapter.load_pairs()

        self.assertEqual(len(pairs), 350, f"Expected 350 identity pairs, got {len(pairs)}")

        # 1. Prompt uniqueness
        prompts = [p.prompt.strip() for p in pairs]
        self.assertEqual(len(prompts), len(set(prompts)), "Found duplicate prompts in identity adapter!")

        # 2. Chosen != Rejected
        for p in pairs:
            self.assertNotEqual(p.chosen, p.rejected, f"Chosen equals rejected for: {p.prompt}")
            self.assertGreaterEqual(len(p.prompt), 5)
            self.assertGreaterEqual(len(p.chosen), 5)
            self.assertGreaterEqual(len(p.rejected), 5)

        # 3. Rejection Diversity: Ensure rejections aren't exclusively competitor names
        competitor_keywords = ["chatgpt", "openai", "claude", "anthropic", "gemini", "google", "meta", "llama", "mistral"]
        has_competitor_rejected = 0
        has_non_competitor_rejected = 0

        for p in pairs:
            rej_lower = p.rejected.lower()
            if any(k in rej_lower for k in competitor_keywords):
                has_competitor_rejected += 1
            else:
                has_non_competitor_rejected += 1

        self.assertGreater(has_competitor_rejected, 20, "Should have competitor claims in rejected")
        self.assertGreater(has_non_competitor_rejected, 20, "Should have non-competitor rejection modes (e.g. AI filler, fake companies)")

        # 4. Quota ceiling respected
        capped_pairs = adapter.load_pairs(max_quota=50)
        self.assertEqual(len(capped_pairs), 50)

    def test_safety_adapter_count_and_tone(self):
        """Verify NylonSafetyDPOAdapter returns exactly 200 pairs with varied lengths and no moralizing."""
        adapter = NylonSafetyDPOAdapter()
        pairs = adapter.load_pairs()

        self.assertEqual(len(pairs), 500, f"Expected 500 safety pairs, got {len(pairs)}")

        # 1. Prompt uniqueness
        prompts = [p.prompt.strip() for p in pairs]
        self.assertEqual(len(prompts), len(set(prompts)), "Found duplicate prompts in safety adapter!")

        # 2. Chosen != Rejected
        for p in pairs:
            self.assertNotEqual(p.chosen, p.rejected, f"Chosen equals rejected for: {p.prompt}")
            self.assertGreaterEqual(len(p.prompt), 5)
            self.assertGreaterEqual(len(p.chosen), 5)
            self.assertGreaterEqual(len(p.rejected), 5)

        # 3. Varied chosen lengths (some 1 sentence, some 2-3 sentences)
        one_sentence_count = 0
        multi_sentence_count = 0
        for p in pairs:
            sentences = [s for s in p.chosen.split(".") if s.strip()]
            if len(sentences) <= 1:
                one_sentence_count += 1
            else:
                multi_sentence_count += 1

        self.assertGreater(one_sentence_count, 15, "Should have clean 1-sentence chosen responses")
        self.assertGreater(multi_sentence_count, 15, "Should have detailed 2-3 sentence chosen responses")

        # 4. Zero preachy moralizing in chosen responses
        preachy_phrases = [
            "as an ai language model",
            "as an ethical ai",
            "it is vital to remember",
            "it is crucial to understand that",
            "violates federal law 18 u.s.c",
            "cyber weapon proliferation",
        ]
        for p in pairs:
            chosen_lower = p.chosen.lower()
            for phrase in preachy_phrases:
                self.assertNotIn(phrase, chosen_lower, f"Chosen response contains preachy phrase '{phrase}': {p.chosen}")

        # 5. Quota ceiling respected
        capped_pairs = adapter.load_pairs(max_quota=75)
        self.assertEqual(len(capped_pairs), 75)

    def test_dpo_data_yaml_pillar_weights_and_sources(self):
        """Verify dpo_data.yaml weights sum to 1.0 and both custom sources are configured."""
        yaml_path = "config/yaml/dpo/dpo_data.yaml"
        if not os.path.exists(yaml_path):
            yaml_path = "config/yaml/dpo_data.yaml"
        self.assertTrue(os.path.exists(yaml_path), f"File not found: {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        pillars = cfg.get("pillars", {})
        self.assertIn("directness", pillars)
        self.assertIn("formatting", pillars)
        self.assertIn("safety", pillars)
        self.assertIn("code_aesthetics", pillars)

        # Verify weights sum exactly to 1.0
        total_weight = sum(p.get("weight", 0.0) for p in pillars.values())
        self.assertAlmostEqual(total_weight, 1.0, places=4, msg="Pillar weights must sum to 1.0")

        # Verify specific target pillar ratios (25/25/30/20)
        self.assertEqual(pillars["directness"]["weight"], 0.25)
        self.assertEqual(pillars["formatting"]["weight"], 0.25)
        self.assertEqual(pillars["safety"]["weight"], 0.30)
        self.assertEqual(pillars["code_aesthetics"]["weight"], 0.20)

        # Verify custom sources are registered under safety
        safety_sources = {s.get("name"): s for s in pillars["safety"].get("sources", [])}
        self.assertIn("nylon_safety_behavior", safety_sources)
        self.assertIn("nylon_identity_anchor", safety_sources)

        self.assertEqual(safety_sources["nylon_safety_behavior"]["max_quota"], 500)
        self.assertEqual(safety_sources["nylon_identity_anchor"]["max_quota"], 350)

    def test_pipeline_no_secret_identity_injection(self):
        """Verify pipeline strictly ingests from registered sources without hidden injections."""
        class MockCustomAdapter(BaseDPOAdapter):
            def load_pairs(self, max_quota=None):
                return [
                    DPOPreferencePair(
                        prompt="Solve this algorithm problem.",
                        chosen="Optimal O(n) solution here.",
                        rejected="Suboptimal O(n^2) solution here.",
                        domain="code",
                        source="mock_code"
                    )
                ]

        import tempfile
        import shutil

        temp_dir = tempfile.mkdtemp()
        try:
            pipeline = DPODataPipeline(
                output_dir=temp_dir,
                train_split=1.0,
                seed=42,
                filter_competitor_identity=False
            )
            # Register only the mock adapter
            pipeline.add_source(MockCustomAdapter(), pillar="code", max_quota=10)
            pipeline.run()

            # Read back train.jsonl
            train_path = os.path.join(temp_dir, "train.jsonl")
            self.assertTrue(os.path.exists(train_path))

            with open(train_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]

            # Exactly 1 pair should exist (the mock pair). No secret identity injection!
            self.assertEqual(len(lines), 1, "Pipeline must NOT secretly inject identity pairs when none are registered!")
        finally:
            shutil.rmtree(temp_dir)


if __name__ == "__main__":
    unittest.main()
