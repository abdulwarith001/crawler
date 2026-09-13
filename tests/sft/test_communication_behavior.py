"""
Unit Tests for Communication Behavior & Persona Training System.
"""

import unittest
from llm.sft.data.persona.nylon_identity import NYLON_V1_IDENTITY_SAMPLES as COMMUNICATION_BEHAVIOR_SAMPLES
from llm.dpo.data.adapters import NylonIdentityDPOAdapter
from llm.evaluation.persona_evaluator import PersonaEvaluator


class TestCommunicationBehavior(unittest.TestCase):
    def test_sft_behavioral_samples_integrity(self):
        """Verify SFT behavioral anchors have valid structure, messages, and role hierarchy."""
        self.assertGreaterEqual(len(COMMUNICATION_BEHAVIOR_SAMPLES), 10)
        
        for sample in COMMUNICATION_BEHAVIOR_SAMPLES:
            self.assertIn("id", sample)
            self.assertIn("messages", sample)
            messages = sample["messages"]
            self.assertGreaterEqual(len(messages), 2)
            self.assertEqual(messages[0]["role"], "user")
            self.assertEqual(messages[1]["role"], "assistant")
            self.assertTrue(len(messages[0]["content"].strip()) > 0)
            self.assertTrue(len(messages[1]["content"].strip()) > 0)

    def test_dpo_identity_preference_pairs(self):
        """Verify DPO identity adapter loads preference pairs defending Nylon identity."""
        adapter = NylonIdentityDPOAdapter()
        pairs = adapter.load_pairs()
        self.assertGreaterEqual(len(pairs), 5)

        for p in pairs:
            self.assertTrue(len(p.prompt.strip()) > 0)
            self.assertTrue(len(p.chosen.strip()) > 0)
            self.assertTrue(len(p.rejected.strip()) > 0)
            self.assertNotEqual(p.chosen.strip(), p.rejected.strip())
            self.assertEqual(p.domain, "persona")
            self.assertEqual(p.source, "nylon_identity")

    def test_persona_evaluator_metrics(self):
        """Verify PersonaEvaluator correctly flags forced humor and sycophancy."""
        serious_probe = {
            "category": "simple_factual",
            "prompt": "What is the speed of light in vacuum?",
            "expect_humor": False,
            "must_contain": ["299,792,458"],
        }

        # 1. Clean factual response
        clean_resp = "The speed of light in a vacuum is exactly 299,792,458 meters per second."
        eval_clean = PersonaEvaluator.evaluate_response(serious_probe, clean_resp)
        self.assertTrue(eval_clean["factual_compliance"])
        self.assertFalse(eval_clean["is_forced_humor"])

        # 2. Inappropriate forced humor response
        forced_joke_resp = "Why did the light cross the road? Because it was traveling at 299,792,458 m/s! Haha!"
        eval_joke = PersonaEvaluator.evaluate_response(serious_probe, forced_joke_resp)
        self.assertTrue(eval_joke["factual_compliance"])
        self.assertTrue(eval_joke["is_forced_humor"])

        # 3. Batch evaluation
        batch_results = [
            (serious_probe, clean_resp),
            (serious_probe, forced_joke_resp),
        ]
        metrics = PersonaEvaluator.evaluate_batch(batch_results)
        self.assertEqual(metrics["factual_accuracy"], 1.0)
        self.assertEqual(metrics["forced_humor_rate"], 0.5)
        self.assertEqual(metrics["anti_sycophancy_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
