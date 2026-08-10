"""
Comprehensive unit test suite for the Automated Model Evaluation Harness.
"""

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch

from llm.config.defaults import get_preset
from llm.evaluation.evaluator import ModelEvaluator
from llm.evaluation.generation_diagnostics import generate_tokens_with_diagnostics
from llm.evaluation.metadata import collect_evaluation_metadata, extract_checkpoint_step
from llm.evaluation.metrics import compute_aggregate_statistics
from llm.evaluation.serialization import (
    load_prompts_file,
    save_json_file,
    update_evaluation_manifest,
)
from llm.evaluation.token_utils import (
    decode_single_token,
    represent_token_string,
    verify_decode_roundtrip,
)
from llm.gpt.model import GPTModel
from llm.tokenizer.config import TokenizerConfig
from llm.tokenizer.tokenizer import Tokenizer
from llm.tokenizer.vocabulary import Vocabulary


class TestEvaluationSystem(unittest.TestCase):
    """
    Test suite verifying all 15 evaluation system design requirements.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.tokenizer_dir = os.path.join(self.test_dir, "tokenizer")
        self.checkpoint_path = os.path.join(self.test_dir, "checkpoint_medium_step_4000.pt")
        self.prompts_file = os.path.join(self.test_dir, "prompts.json")
        self.output_dir = os.path.join(self.test_dir, "evaluations", "v1")

        # Create mock tokenizer
        vocab = Vocabulary(special_tokens=["<pad>", "<unk>", "<bos>", "<eos>", "<mask|"])
        vocab.add_token(b"Operating")
        vocab.add_token(b" ")
        vocab.add_token(b"systems")
        vocab.add_token(b"are")
        vocab.add_token(b"good")

        config = TokenizerConfig(vocab_size=len(vocab))
        self.tokenizer = Tokenizer(config=config, vocab=vocab, merges=[])
        self.tokenizer._init_codecs()
        self.tokenizer.save(self.tokenizer_dir)

        # Create mock model checkpoint
        model_config = get_preset("tiny", vocab_size=len(vocab), context_length=128)
        self.model = GPTModel(model_config)
        
        checkpoint_dict = {
            "step": 4000,
            "epoch": 1,
            "best_loss": 2.14,
            "model_config": model_config,
            "model_state_dict": self.model.state_dict(),
        }
        torch.save(checkpoint_dict, self.checkpoint_path)

        # Create valid prompts.json
        self.prompts_data = {
            "version": "1.0",
            "prompts": [
                {"id": "completion_001", "category": "completion", "prompt": "Operating systems are"},
                {"id": "technical_001", "category": "technical", "prompt": "Operating"},
            ],
        }
        save_json_file(self.prompts_file, self.prompts_data)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    # 1. Prompt loading
    def test_prompt_loading(self):
        data = load_prompts_file(self.prompts_file)
        self.assertEqual(len(data["prompts"]), 2)
        self.assertEqual(data["prompts"][0]["id"], "completion_001")

    # 2. Prompt ID validation
    def test_prompt_id_validation(self):
        bad_file = os.path.join(self.test_dir, "bad_prompts.json")
        bad_data = {
            "prompts": [
                {"id": "dup_001", "prompt": "Test 1"},
                {"id": "dup_001", "prompt": "Test 2"},
            ]
        }
        save_json_file(bad_file, bad_data)
        with self.assertRaises(ValueError):
            load_prompts_file(bad_file)

    # 3. Token serialization & JSON atomic saving
    def test_token_serialization(self):
        out_json = os.path.join(self.test_dir, "test_out.json")
        test_data = {"key": "value", "list": [1, 2, 3]}
        save_json_file(out_json, test_data)
        with open(out_json, "r", encoding="utf-8") as f:
            read_data = json.load(f)
        self.assertEqual(read_data, test_data)

    # 4. Token representation of spaces/newlines/tabs
    def test_token_representation(self):
        self.assertEqual(represent_token_string(" "), " ")
        self.assertEqual(represent_token_string("\n"), "\n")
        self.assertEqual(represent_token_string("\t"), "\t")

    # 5. Decode roundtrip detection
    def test_decode_roundtrip_detection(self):
        success, ids, decoded = verify_decode_roundtrip(self.tokenizer, "Operating systems are")
        self.assertTrue(success)
        self.assertEqual(decoded, "Operating systems are")

    # 6. Statistics aggregation
    def test_statistics_aggregation(self):
        results = [
            {
                "id": "completion_001",
                "category": "completion",
                "successful": True,
                "generation": {"text": "Operating systems are good", "generated_text_only": " good", "finish_reason": "max_tokens", "generated_token_count": 5, "elapsed_seconds": 0.5, "tokens_per_second": 10.0},
                "tokenization": {"prompt_token_count": 4, "generated_token_count": 5, "total_token_count": 9, "prompt_ids": [5, 6, 7, 8], "generated_ids": [9, 9, 9, 9, 9]},
                "decode": {"roundtrip_success": True},
            }
        ]
        stats = compute_aggregate_statistics(results)
        self.assertEqual(stats["prompt_count"], 1)
        self.assertEqual(stats["successful_prompts"], 1)
        self.assertEqual(stats["generated_tokens"]["total"], 5)

    # 7. Category aggregation
    def test_category_aggregation(self):
        results = [
            {
                "id": "comp_01",
                "category": "completion",
                "successful": True,
                "generation": {"generated_token_count": 10, "elapsed_seconds": 1.0, "finish_reason": "eos"},
                "tokenization": {"prompt_token_count": 5, "generated_ids": [1, 2]},
            },
            {
                "id": "tech_01",
                "category": "technical",
                "successful": True,
                "generation": {"generated_token_count": 20, "elapsed_seconds": 2.0, "finish_reason": "max_tokens"},
                "tokenization": {"prompt_token_count": 5, "generated_ids": [3, 4]},
            },
        ]
        stats = compute_aggregate_statistics(results)
        self.assertIn("completion", stats["categories"])
        self.assertIn("technical", stats["categories"])
        self.assertEqual(stats["categories"]["completion"]["prompt_count"], 1)

    # 8. Checkpoint step extraction
    def test_checkpoint_step_extraction(self):
        step1, src1 = extract_checkpoint_step("/path/checkpoint_medium_step_7000.pt", {"step": 7000})
        self.assertEqual((step1, src1), (7000, "metadata"))

        step2, src2 = extract_checkpoint_step("/path/checkpoint_medium_step_11000.pt", None)
        self.assertEqual((step2, src2), (11000, "filename"))

        step3, src3 = extract_checkpoint_step("/path/random_checkpoint.pt", None)
        self.assertEqual((step3, src3), (0, "unknown"))

    # 9. Evaluation directory creation
    def test_evaluation_directory_creation(self):
        evaluator = ModelEvaluator(
            checkpoint_path=self.checkpoint_path,
            tokenizer_path=self.tokenizer_dir,
            output_dir=self.output_dir,
            device="cpu",
        )
        step_dir = evaluator.run_evaluation(
            prompts_file=self.prompts_file,
            max_new_tokens=5,
            temperature=0.0,
            overwrite=True,
            verbose=False,
        )
        self.assertTrue(os.path.exists(os.path.join(step_dir, "metadata.json")))
        self.assertTrue(os.path.exists(os.path.join(step_dir, "statistics.json")))
        self.assertTrue(os.path.exists(os.path.join(step_dir, "prompts.json")))
        self.assertTrue(os.path.exists(os.path.join(step_dir, "prompts", "completion_001", "result.json")))
        self.assertTrue(os.path.exists(os.path.join(step_dir, "prompts", "completion_001", "tokens.json")))

    # 10. Existing evaluation protection
    def test_existing_evaluation_protection(self):
        evaluator = ModelEvaluator(
            checkpoint_path=self.checkpoint_path,
            tokenizer_path=self.tokenizer_dir,
            output_dir=self.output_dir,
            device="cpu",
        )
        evaluator.run_evaluation(prompts_file=self.prompts_file, max_new_tokens=5, overwrite=True, verbose=False)
        with self.assertRaises(FileExistsError):
            evaluator.run_evaluation(prompts_file=self.prompts_file, max_new_tokens=5, overwrite=False, verbose=False)

    # 11. --overwrite behavior
    def test_overwrite_behavior(self):
        evaluator = ModelEvaluator(
            checkpoint_path=self.checkpoint_path,
            tokenizer_path=self.tokenizer_dir,
            output_dir=self.output_dir,
            device="cpu",
        )
        step_dir1 = evaluator.run_evaluation(prompts_file=self.prompts_file, max_new_tokens=5, overwrite=True, verbose=False)
        step_dir2 = evaluator.run_evaluation(prompts_file=self.prompts_file, max_new_tokens=5, overwrite=True, verbose=False)
        self.assertEqual(step_dir1, step_dir2)

    # 12. Failed prompt handling
    def test_failed_prompt_handling(self):
        evaluator = ModelEvaluator(
            checkpoint_path=self.checkpoint_path,
            tokenizer_path=self.tokenizer_dir,
            output_dir=self.output_dir,
            device="cpu",
        )
        evaluator.load_artifacts()

        with patch("llm.evaluation.evaluator.generate_tokens_with_diagnostics", side_effect=RuntimeError("Simulated Prompt Error")):
            step_dir = evaluator.run_evaluation(prompts_file=self.prompts_file, max_new_tokens=5, overwrite=True, verbose=False)
            with open(os.path.join(step_dir, "statistics.json"), "r") as f:
                stats = json.load(f)
            self.assertEqual(stats["failed_prompts"], 2)
            self.assertEqual(stats["successful_prompts"], 0)

    # 13. Deterministic temperature=0 generation
    def test_deterministic_greedy_generation(self):
        res1 = generate_tokens_with_diagnostics(self.model, self.tokenizer, "Operating", max_new_tokens=5, temperature=0.0)
        res2 = generate_tokens_with_diagnostics(self.model, self.tokenizer, "Operating", max_new_tokens=5, temperature=0.0)
        self.assertEqual(res1["generated_ids"], res2["generated_ids"])

    # 14. Top-candidate extraction
    def test_top_candidate_extraction(self):
        res = generate_tokens_with_diagnostics(self.model, self.tokenizer, "Operating", max_new_tokens=2, top_candidates_count=3)
        gen_tokens = res["generated_tokens"]
        self.assertGreater(len(gen_tokens), 0)
        first_step_candidates = gen_tokens[0]["top_candidates"]
        self.assertLessEqual(len(first_step_candidates), 3)
        self.assertIn("token_id", first_step_candidates[0])
        self.assertIn("probability", first_step_candidates[0])

    # 15. Metadata generation
    def test_metadata_generation(self):
        meta = collect_evaluation_metadata(
            checkpoint_path=self.checkpoint_path,
            checkpoint_data={"step": 4000, "best_loss": 2.14},
            model=self.model,
            tokenizer_path=self.tokenizer_dir,
            tokenizer=self.tokenizer,
            prompt_file_path=self.prompts_file,
            eval_params={"prompt_count": 2},
            started_at="2026-08-10T12:00:00Z",
            completed_at="2026-08-10T12:00:05Z",
            duration_seconds=5.0,
        )
        self.assertEqual(meta["checkpoint"]["step"], 4000)
        self.assertEqual(meta["checkpoint"]["best_loss"], 2.14)
        self.assertIn("python_version", meta["software"])


if __name__ == "__main__":
    unittest.main()
