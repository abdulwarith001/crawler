"""
Unit tests for CLI Stage 1 Training Entrypoint (cli/train.py).
"""

import os
import tempfile
import pytest
from cli.pretraining.train import main


def test_train_cli_missing_dataset_fails_without_demo_flag():
    with tempfile.TemporaryDirectory() as tmp_dir:
        cfg_path = os.path.join(tmp_dir, "train.yaml")
        with open(cfg_path, "w") as f:
            f.write("preset: tiny\ndataset_dir: non_existent_dir_999\nbatch_size: 2\ncontext_length: 128\nlearning_rate: 0.0001\nepochs: 1\n")

        # Must fail immediately with exit code 1 if dataset is missing and --demo is omitted
        ret = main(["--config", cfg_path])
        assert ret == 1


def test_train_cli_synthetic_demo_flag():
    with tempfile.TemporaryDirectory() as tmp_dir:
        cfg_path = os.path.join(tmp_dir, "train.yaml")
        ckpt_dir = os.path.join(tmp_dir, "checkpoints")
        with open(cfg_path, "w") as f:
            f.write(f"preset: tiny\ndataset_dir: {tmp_dir}\ncheckpoint_dir: {ckpt_dir}\nbatch_size: 2\ncontext_length: 64\nlearning_rate: 0.0001\nepochs: 1\nversion: v1_test_demo\n")

        # Should succeed when --demo flag is passed explicitly
        ret = main(["--config", cfg_path, "--demo"])
        assert ret == 0
