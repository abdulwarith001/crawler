"""
End-to-end Integration Tests for the Evaluation Pipeline.
"""

import json
import os
import shutil
import tempfile
import pytest
import torch

from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer
from llm.evaluation.contract import RunDirectoryManager
from llm.evaluation.manifest_builder import ManifestBuilder
from llm.evaluation.mcq_engine import MCQEngine, MultipleChoiceExample
from llm.evaluation.benchmarks.mmlu import MMLUAdapter
from llm.evaluation.reasoning_evaluator import ReasoningEvaluator
from llm.evaluation.code_evaluator import CodeEvaluator
from llm.evaluation.report_generator import ReportGenerator


def test_end_to_end_evaluation_run_and_reporting():
    """Verify that an entire evaluation run produces valid JSON and Markdown artifacts."""
    temp_dir = tempfile.mkdtemp(prefix="test_eval_run_")

    try:
        # 1. Setup Mini Model & Checkpoint
        cfg = ModelConfig(
            vocab_size=100,
            context_length=64,
            embedding_dim=64,
            num_layers=2,
            num_heads=2,
            mlp_hidden_dim=128,
            device="cpu",
            dtype="float32",
            seed=42,
        )
        model = GPTModel(cfg, seed=42)

        ckpt_path = os.path.join(temp_dir, "checkpoint_test.pt")
        ckpt_data = {
            "step": 1000,
            "epoch": 1,
            "model_config": cfg.to_dict(),
            "model_version": "V2_GPT_MINI",
            "model_state_dict": model.state_dict(),
        }
        torch.save(ckpt_data, ckpt_path)

        # 2. Setup Mock Tokenizer
        tok = Tokenizer()
        tok.vocab.token_to_id = {f"token_{i}": i for i in range(100)}
        tok.vocab.id_to_token = {i: f"token_{i}" for i in range(100)}
        tok.vocab.token_to_id["<|endofdoc|>"] = 99
        tok.vocab.id_to_token[99] = "<|endofdoc|>"
        tok.encode = lambda text, allowed_special=True: [abs(hash(w)) % 90 + 1 for w in text.split()] or [1]
        tok.decode = lambda ids, skip_special_tokens=True: " ".join([f"w_{i}" for i in ids])

        tok_dir = os.path.join(temp_dir, "tokenizer")
        os.makedirs(tok_dir, exist_ok=True)
        with open(os.path.join(tok_dir, "vocab.json"), "w") as f:
            json.dump(tok.vocab.token_to_id, f)

        # 3. Setup Run Directory & Manifest
        run_mgr = RunDirectoryManager(
            base_dir=os.path.join(temp_dir, "evaluations"),
            model_name="V2_GPT_MINI",
            checkpoint_tag="step_1000",
            seed=42,
        )
        run_dir = run_mgr.initialize_directories()

        ManifestBuilder.build_manifest(
            model=model,
            checkpoint_path=ckpt_path,
            checkpoint_data=ckpt_data,
            tokenizer=tok,
            tokenizer_path=tok_dir,
            eval_config={"test": True},
            run_dir=run_dir,
            enabled_suites=["all"],
            split="validation",
            device="cpu",
            dtype="float32",
        )

        # 4. Run Mini MCQ
        mcq_engine = MCQEngine(model=model, tokenizer=tok, device=torch.device("cpu"), dtype=torch.float32)
        examples = [
            MultipleChoiceExample(id="m1", prompt="What is 2+2?", choices=[" 4", " 5"], gold_index=0, category="STEM"),
            MultipleChoiceExample(id="m2", prompt="Who wrote Hamlet?", choices=[" Shakespeare", " Dickens"], gold_index=0, category="Humanities"),
        ]
        mcq_res = mcq_engine.evaluate_benchmark("mmlu", "1.0.0", examples)
        with open(os.path.join(run_mgr.benchmarks_dir, "mmlu.json"), "w") as f:
            json.dump({
                "benchmark_name": mcq_res.benchmark_name,
                "version": mcq_res.benchmark_version,
                "accuracy": mcq_res.accuracy,
                "completed_examples": mcq_res.completed_examples,
                "category_breakdown": mcq_res.category_breakdown,
            }, f, indent=2)

        # 5. Synthesize Reports
        summary = ReportGenerator.generate(run_dir)
        ManifestBuilder.update_manifest_status(run_dir, status="COMPLETED", summary=summary)

        # 6. Verify Artifacts
        assert os.path.exists(os.path.join(run_dir, "eval_manifest.json"))
        assert os.path.exists(os.path.join(run_dir, "summary.json"))
        assert os.path.exists(os.path.join(run_dir, "summary.md"))

        with open(os.path.join(run_dir, "summary.json"), "r") as f:
            saved_summary = json.load(f)
            assert saved_summary["model_name"] == "V2_GPT_MINI"
            assert "mmlu" in saved_summary["benchmarks"]

        with open(os.path.join(run_dir, "summary.md"), "r") as f:
            md_text = f.read()
            assert "Base Model Evaluation Report" in md_text
            assert "MMLU" in md_text
            assert "Cryptographic Reproducibility Manifest" in md_text

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
