"""
Unit tests for CLI Text Generation Entrypoint (cli/generate.py).
"""

import os
import tempfile
import pytest
from cli.pretraining.generate import main


def test_generation_cli_missing_tokenizer_fail():
    with tempfile.TemporaryDirectory() as tmp_dir:
        fake_cfg = os.path.join(tmp_dir, "gen.yaml")
        with open(fake_cfg, "w") as f:
            f.write("checkpoint: fake_ckpt.pt\ntokenizer: non_existent_tokenizer_dir_999\npreset: medium\n")

        ret = main(["--config", fake_cfg])
        assert ret == 1
