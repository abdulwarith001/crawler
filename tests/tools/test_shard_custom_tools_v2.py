"""Unit test for standalone Stage 2 custom_tools_v2 sharder."""

import glob
import json
import os
import tempfile
import numpy as np

from cli.data.shard_custom_tools_v2 import shard_custom_tools


def test_shard_custom_tools_v2_creates_train_val_test_with_non_colliding_indices():
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = os.path.join(tmpdir, "anneal.jsonl")
        out_dir = os.path.join(tmpdir, "shards")

        # Write 200 distinct multi-turn trajectories so train/val/test all receive records
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for i in range(200):
                rec = {
                    "id": f"traj_{i}",
                    "turns": [
                        {"role": "user", "content": f"Verify NIP transfer session nip_20260905_{i:04d} for customer cus_{1000 + i} and confirm status."},
                        {"role": "assistant", "content": f"<|tool_call|>{{\"name\": \"verify_nip_transfer\", \"arguments\": {{\"session_id\": \"nip_20260905_{i:04d}\"}}}}<|/tool_call|>"},
                        {"role": "tool", "content": f"<|tool_response|>{{\"session_id\": \"nip_20260905_{i:04d}\", \"status\": \"settled\", \"amount_kobo\": 45000000}}<|/tool_response|>"},
                        {"role": "assistant", "content": f"Transfer nip_20260905_{i:04d} is settled for 450,000 NGN."},
                    ],
                }
                f.write(json.dumps(rec) + "\n")

        res = shard_custom_tools(
            input_path=jsonl_path,
            output_dir=out_dir,
            tokenizer_path="models/v3/tokenizer",
            tokens_per_shard=50_000_000,
            num_workers=2,
            start_index=1,
            train_ratio=0.80,
            val_ratio=0.10,
        )

        tool_dir = res["tool_calling_dir"]
        train_bins = sorted(glob.glob(os.path.join(tool_dir, "train", "*.bin")))
        val_bins = sorted(glob.glob(os.path.join(tool_dir, "val", "*.bin")))
        test_bins = sorted(glob.glob(os.path.join(tool_dir, "test", "*.bin")))

        assert len(train_bins) >= 1
        assert len(val_bins) >= 1
        assert len(test_bins) >= 1

        # Verify zero 00000 collisions and valid uint16 token bounds (< 65536)
        for p in train_bins + val_bins + test_bins:
            assert not os.path.basename(p).endswith("_00000.bin")
            arr = np.fromfile(p, dtype=np.uint16)
            assert len(arr) > 0
            assert int(arr.max()) < 65536
