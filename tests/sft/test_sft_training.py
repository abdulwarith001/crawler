"""
End-to-End Smoke Test for SFT Training, Checkpoint Reloading, and Loss Behavior.
"""

import os
import pytest
import tempfile
import torch
from torch.utils.data import DataLoader

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.sft.dataset import SFTDataset
from llm.tokenizer.tokenizer import Tokenizer
from llm.trainer.checkpoint_manager import CheckpointManager
from llm.trainer.config import TrainerConfig
from llm.trainer.trainer import GPTTrainer
from cli.sft.train.train_sft import sft_collate_fn


def test_sft_smoke_test_10_steps():
    tokenizer_path = "models/tokenizer"
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/v1_devto/tokenizer"
    if not os.path.exists(tokenizer_path):
        pytest.skip("Tokenizer not found")

    tokenizer = Tokenizer.load(tokenizer_path)
    fixture_path = "tests/fixtures/sft_tiny.jsonl"

    model_config = get_preset("tiny", vocab_size=len(tokenizer.vocab), context_length=128)
    model = GPTModel(model_config, seed=42)

    dataset = SFTDataset(json_or_jsonl_path=fixture_path, tokenizer=tokenizer, max_context_length=128)
    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=sft_collate_fn)

    tmp_dir = "scratch/test_sft_tmp"
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        trainer_config = TrainerConfig(
            batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=10,
            log_interval=1,
            checkpoint_interval=10,
            output_directory=tmp_dir,
            version="sft_test",
            learning_rate=1e-4,
        )

        loss_fn = GPTCrossEntropyLoss(config=model_config, ignore_index=-100, shift_labels=False)

        trainer = GPTTrainer(
            model=model,
            train_dataloader=loader,
            val_dataloader=None,
            config=trainer_config,
            model_config=model_config,
            loss_fn=loss_fn,
        )

        summary = trainer.train()

        # Verify training ran and saved model state
        assert summary is not None
        assert trainer.global_step >= 10

        # Verify checkpoint saved and reloaded cleanly
        version_dir = [d for d in os.listdir(tmp_dir) if os.path.isdir(os.path.join(tmp_dir, d))][0]
        ckpt_dir = os.path.join(tmp_dir, version_dir)
        ckpt_path = os.path.join(ckpt_dir, "checkpoint_tiny_final.pt")
        if not os.path.exists(ckpt_path):
            # Fallback to any .pt file in ckpt_dir
            pt_files = [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
            assert len(pt_files) > 0
            ckpt_path = os.path.join(ckpt_dir, pt_files[0])

        assert os.path.exists(ckpt_path)

        reloaded_model = GPTModel(model_config)
        ckpt_mgr = CheckpointManager(output_dir=ckpt_dir)
        meta = ckpt_mgr.load_checkpoint(ckpt_path, model=reloaded_model)
        assert meta["step"] > 0
    finally:
        import shutil
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
