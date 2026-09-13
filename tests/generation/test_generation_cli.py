"""
Unit tests for CLI Text Generation Entrypoint (cli/generate/run.py).
"""

import os
import tempfile
import pytest
from cli.generate.run import main


def test_generation_cli_missing_tokenizer_fail():
    with tempfile.TemporaryDirectory() as tmp_dir:
        fake_cfg = os.path.join(tmp_dir, "gen.yaml")
        with open(fake_cfg, "w", encoding="utf-8") as f:
            f.write("checkpoint: non_existent_checkpoint_999.pt\ntokenizer: non_existent_tokenizer_dir_999\n")
        ret = main(["--config", fake_cfg])
        assert ret == 1
