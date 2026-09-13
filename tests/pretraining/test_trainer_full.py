"""
Unit tests for GPTTrainer, TrainingLoop, Evaluator, CheckpointManager, MetricsTracker, and EarlyStopping.
"""

import os
import tempfile
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.trainer.checkpoint_manager import CheckpointManager
from llm.trainer.config import TrainerConfig
from llm.trainer.evaluator import Evaluator
from llm.trainer.exceptions import InvalidTrainerConfigError
from llm.trainer.metrics import MetricsTracker
from llm.trainer.progress import EarlyStopping
from llm.trainer.trainer import GPTTrainer
from llm.trainer.validator import validate_trainer_setup


def test_trainer_end_to_end():
    model_config = ModelConfig(
        vocab_size=100,
        context_length=16,
        embedding_dim=64,
        num_layers=2,
        num_heads=2,
        mlp_hidden_dim=256,
    )
    model = GPTModel(model_config, seed=42)

    dummy_x = torch.randint(0, 100, (16, 16), dtype=torch.long)
    dummy_y = torch.randint(0, 100, (16, 16), dtype=torch.long)
    train_dataset = TensorDataset(dummy_x, dummy_y)
    train_loader = DataLoader(train_dataset, batch_size=4)

    val_x = torch.randint(0, 100, (8, 16), dtype=torch.long)
    val_y = torch.randint(0, 100, (8, 16), dtype=torch.long)
    val_dataset = TensorDataset(val_x, val_y)
    val_loader = DataLoader(val_dataset, batch_size=4)

    with tempfile.TemporaryDirectory() as tmp_dir:
        trainer_config = TrainerConfig(
            batch_size=4,
            gradient_accumulation_steps=2,
            epochs=2,
            log_interval=1,
            eval_interval=2,
            checkpoint_interval=2,
            output_directory=tmp_dir,
            seed=42,
        )

        trainer = GPTTrainer(
            model=model,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            config=trainer_config,
            model_config=model_config,
        )

        summary = trainer.train()

        assert summary["global_step"] > 0
        assert summary["total_epochs"] == 2
        assert summary["best_eval_loss"] is not None

        # Check saved checkpoint files
        assert os.path.exists(summary["checkpoint_path"])


def test_evaluator():
    model_config = ModelConfig(vocab_size=50, context_length=8, embedding_dim=32, num_layers=1, num_heads=2)
    model = GPTModel(model_config)

    val_x = torch.randint(0, 50, (8, 8), dtype=torch.long)
    val_y = torch.randint(0, 50, (8, 8), dtype=torch.long)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=4)

    from llm.loss.cross_entropy import GPTCrossEntropyLoss
    loss_fn = GPTCrossEntropyLoss(model_config)
    device = torch.device("cpu")

    eval_loss, eval_ppl = Evaluator.evaluate(model, val_loader, loss_fn, device)

    assert eval_loss > 0.0
    assert eval_ppl > 1.0


def test_early_stopping():
    early_stop = EarlyStopping(patience=2, min_delta=1e-4)

    # Initial eval loss = 5.0 -> new best
    should_stop, is_best = early_stop.step(5.0)
    assert not should_stop and is_best

    # Loss = 5.0 (no improvement) -> count 1
    should_stop, is_best = early_stop.step(5.0)
    assert not should_stop and not is_best

    # Loss = 5.0 (no improvement) -> count 2 -> trigger stop
    should_stop, is_best = early_stop.step(5.0)
    assert should_stop and not is_best


def test_metrics_tracker():
    tracker = MetricsTracker(total_steps=100)
    metrics = tracker.compute_metrics(
        step=10,
        epoch=1,
        train_loss=2.3,
        learning_rate=3e-4,
        batch_size=8,
        seq_len=16,
        gradient_norm=0.5,
        eval_loss=2.4,
    )

    assert metrics["step"] == 10
    assert metrics["train_loss"] == 2.3
    assert metrics["eval_loss"] == 2.4
    assert metrics["perplexity"] > 0
    assert metrics["tokens_per_sec"] > 0
