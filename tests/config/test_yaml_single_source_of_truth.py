"""
Unit tests verifying the Dual Source-of-Truth Contract, Canonical 1b Preset,
Weights-Only Stage 2 Transfer, Architecture Compatibility Validation, and
Data Pipeline SubSource Filter Preservation.
"""

import os
import tempfile
import pytest
import torch
import torch.nn as nn

from llm.config.defaults import get_preset
from llm.config.yaml_config import load_yaml_config
from llm.data_pipeline.config import DataPipelineConfig
from llm.gpt.model import GPTModel
from llm.trainer.checkpoint_manager import CheckpointError, CheckpointManager
from llm.trainer.config import TrainerConfig
from llm.trainer.training_loop import TrainingLoop


def test_1b_preset_canonical_architecture_and_parameters():
    """Verify preset 1b canonically encapsulates Nylon 1.06B architecture and exact parameter counts."""
    p1b = get_preset("1b", vocab_size=65536, context_length=4096)

    # Architectural invariant checks
    assert p1b.num_layers == 24
    assert p1b.embedding_dim == 2048
    assert p1b.mlp_hidden_dim == 5632
    assert p1b.num_heads == 16
    assert p1b.num_kv_heads == 4
    assert p1b.dropout == 0.0
    assert p1b.activation == "swiglu"
    assert p1b.norm_type == "rmsnorm"
    assert p1b.rotary_embeddings is True
    assert p1b.rope_theta == 1000000.0
    assert p1b.bias is False
    assert p1b.tie_embeddings is False

    # Parameter accounting
    param_info = p1b.estimate_parameters()
    # Non-embedding transformer parameters = exactly 1,082,228,736 (~1.082B)
    assert param_info["all_layers_total"] == 1082228736
    # Total parameters with 65,536 vocabulary and untied embeddings = 1,350,666,240
    assert param_info["total_parameters"] == 1350666240


def test_stage1_and_stage2_yaml_configuration_contract():
    """Verify stage1 and stage2 YAML files act as the single source of truth for runtime & experiment."""
    s1_cfg = load_yaml_config("config/yaml/stage1/train.yaml")
    s2_cfg = load_yaml_config("config/yaml/stage2/train.yaml")

    # Both select canonical preset 1b and sequence dimensions
    assert s1_cfg["preset"] == "1b"
    assert s2_cfg["preset"] == "1b"
    assert s1_cfg["context_length"] == 4096
    assert s2_cfg["context_length"] == 4096
    assert s1_cfg["vocab_size"] == 65536
    assert s2_cfg["vocab_size"] == 65536

    # Stage 1: Foundation WSD pre-training
    assert s1_cfg["target_tokens"] == 120_000_000_000
    assert float(s1_cfg["learning_rate"]) == 3e-4
    assert float(s1_cfg["min_learning_rate"]) == 3e-5
    assert s1_cfg["scheduler"] == "wsd"
    assert s1_cfg["warmup_steps"] == 1500
    assert s1_cfg["decay_ratio"] == 0.15
    assert s1_cfg["mixed_precision"] == "bf16"

    # Stage 2: Specialist annealing with explicit weights_only transfer
    assert s2_cfg["target_tokens"] == 7_430_000_000
    assert float(s2_cfg["learning_rate"]) == 1.5e-4
    assert float(s2_cfg["min_learning_rate"]) == 1e-5
    assert s2_cfg["scheduler"] == "cosine"
    assert s2_cfg["decay_ratio"] == 1.0
    assert s2_cfg["warmup_steps"] == 100
    assert s2_cfg["weights_only"] is True
    assert s2_cfg["resume_checkpoint"] == "checkpoints/v3_base/latest.pt"


def test_weights_only_checkpoint_transfer_step_and_optimizer_reset():
    """Verify weights_only=True loads model weights while resetting step=0 and bypassing optimizer/scheduler restore."""
    model_cfg = get_preset("tiny", vocab_size=1000, context_length=64)
    model = GPTModel(model_cfg)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_manager = CheckpointManager(output_dir=tmp_dir)
        ckpt_path = os.path.join(tmp_dir, "stage1_step_50000.pt")

        # Create dummy stage 1 checkpoint at step 50000 with custom weight values
        raw_state = {k: v.clone() for k, v in model.state_dict().items()}
        for k in raw_state:
            raw_state[k].add_(1.0)

        dummy_ckpt = {
            "step": 50000,
            "epoch": 5,
            "samples_consumed": 200000,
            "model_state_dict": raw_state,
            "optimizer_state_dict": {"dummy_opt_state": 1},
            "scheduler_state_dict": {"dummy_sched_state": 2},
            "model_config": model_cfg.to_dict(),
            "world_size": 8,
        }
        torch.save(dummy_ckpt, ckpt_path)

        # Target Stage 2 model
        stage2_model = GPTModel(model_cfg)
        meta = ckpt_manager.load_checkpoint(
            checkpoint_path=ckpt_path,
            model=stage2_model,
            weights_only=True,
            target_model_config=model_cfg,
        )

        # Verify weights-only semantics
        assert meta["step"] == 0
        assert meta["epoch"] == 0
        assert meta["samples_consumed"] == 0
        assert meta.get("weights_only") is True

        # Verify weights were restored
        s2_dict = stage2_model.state_dict()
        first_key = next(iter(raw_state.keys()))
        assert torch.allclose(s2_dict[first_key], raw_state[first_key])


def test_checkpoint_architecture_incompatibility_rejection():
    """Verify CheckpointManager rejects checkpoints whose architecture mismatches the target model."""
    ckpt_cfg = get_preset("tiny", vocab_size=1000, context_length=64)
    ckpt_dict = ckpt_cfg.to_dict()
    ckpt_dict["num_layers"] = 12  # Mismatched layer count

    target_cfg = get_preset("tiny", vocab_size=1000, context_length=64)
    model = GPTModel(target_cfg)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_manager = CheckpointManager(output_dir=tmp_dir)
        ckpt_path = os.path.join(tmp_dir, "mismatched.pt")
        torch.save(
            {
                "step": 100,
                "model_state_dict": model.state_dict(),
                "model_config": ckpt_dict,
            },
            ckpt_path,
        )

        with pytest.raises(CheckpointError) as exc_info:
            ckpt_manager.load_checkpoint(
                checkpoint_path=ckpt_path,
                model=model,
                target_model_config=target_cfg,
            )

        assert "Architecture Incompatibility Error" in str(exc_info.value)
        assert "num_layers" in str(exc_info.value)


def test_stage1_and_stage2_data_pipeline_preserves_filters():
    """Verify DataPipelineConfig preserves subsource quality filters (e.g. min_edu_score)."""
    s1_pipe = DataPipelineConfig.from_yaml("config/yaml/stage1/data_pipeline.yaml")
    s2_pipe = DataPipelineConfig.from_yaml("config/yaml/stage2/data_pipeline.yaml")

    # Stage 1: FineWeb-Edu subsource has min_edu_score: 4.0
    fw_edu_s1 = next(s for s in s1_pipe.sources["knowledge_pool"].sub_sources if s.name == "fineweb-edu")
    assert fw_edu_s1.filters.get("min_edu_score") == 4.0

    # Stage 2: FineWeb-Edu anchor has min_edu_score: 4.5
    fw_edu_s2 = next(s for s in s2_pipe.sources["knowledge_anchor"].sub_sources if s.name == "fineweb-edu")
    assert fw_edu_s2.filters.get("min_edu_score") == 4.5


def test_trainer_config_mixed_precision_and_training_loop():
    """Verify TrainerConfig properly handles mixed_precision and configures TrainingLoop."""
    cfg_bf16 = TrainerConfig(batch_size=2, mixed_precision="bf16")
    assert cfg_bf16.mixed_precision == "bf16"

    loop = TrainingLoop(config=cfg_bf16, device=torch.device("cpu"))
    assert loop.amp_dtype == torch.bfloat16

    cfg_fp16 = TrainerConfig(batch_size=2, mixed_precision="fp16")
    loop_fp16 = TrainingLoop(config=cfg_fp16, device=torch.device("cpu"))
    assert loop_fp16.amp_dtype == torch.float16
