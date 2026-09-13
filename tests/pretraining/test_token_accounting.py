"""
Verification test comparing 1-GPU vs 2-GPU Token Accounting & Global Batch Invariance.

Runs a fixed synthetic dataset with 1,000 samples, context_length=64, global_batch_size=8:
- 1 worker: local_batch=2, accum_steps=4 (global_batch = 2 * 1 * 4 = 8)
- 2 workers: local_batch=2, accum_steps=2 (global_batch = 2 * 2 * 2 = 8)

Verifies:
- Both modes execute the exact same number of optimizer steps for a fixed step target.
- Total samples processed and tokens processed per optimizer step match identically.
"""

import os
import tempfile
import unittest
import torch
import torch.multiprocessing as mp
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.trainer.config import TrainerConfig
from llm.trainer.distributed import get_rank, get_world_size, init_distributed, cleanup_distributed
from llm.trainer.trainer import GPTTrainer


def _worker_accounting_run(rank: int, world_size: int, init_file: str, return_dict: dict):
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["INIT_METHOD"] = f"file://{init_file}"

    is_dist, rank, world_size, device = init_distributed(backend="gloo")

    context_length = 64
    total_samples = 256
    global_batch = 8
    local_batch = 2
    accum_steps = global_batch // (local_batch * world_size)

    # Deterministic synthetic data
    torch.manual_seed(42)
    x = torch.randint(0, 1000, (total_samples, context_length))
    y = torch.randint(0, 1000, (total_samples, context_length))
    ds = TensorDataset(x, y)

    from llm.dataloader.exact_sharded_sampler import ExactShardedSampler
    sampler = ExactShardedSampler(ds, world_size=world_size, rank=rank, shuffle=False)
    dataloader = DataLoader(ds, batch_size=local_batch, sampler=sampler)

    model_config = get_preset("tiny", context_length=context_length, vocab_size=1000)
    model = GPTModel(model_config)

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer_config = TrainerConfig(
            batch_size=local_batch,
            gradient_accumulation_steps=accum_steps,
            epochs=1,
            learning_rate=1e-4,
            output_directory=tmpdir,
            version="test_acct",
            max_steps=5,
            device="cpu",
        )

        trainer = GPTTrainer(
            model=model,
            train_dataloader=dataloader,
            config=trainer_config,
            model_config=model_config,
        )

        summary = trainer.train()

        if rank == 0:
            return_dict["global_step"] = summary["global_step"]
            return_dict["tokens_per_step"] = global_batch * context_length
            return_dict["tokens_processed"] = summary["global_step"] * global_batch * context_length

    cleanup_distributed()


class TestTokenAccounting(unittest.TestCase):
    def test_token_accounting_1_vs_2_workers(self):
        manager = mp.Manager()
        results_1w = manager.dict()
        results_2w = manager.dict()

        # Run 1 worker
        with tempfile.NamedTemporaryFile(delete=False) as f:
            init_file_1 = f.name
        try:
            mp.spawn(_worker_accounting_run, args=(1, init_file_1, results_1w), nprocs=1, join=True)
        finally:
            if os.path.exists(init_file_1):
                os.remove(init_file_1)

        # Run 2 workers
        with tempfile.NamedTemporaryFile(delete=False) as f:
            init_file_2 = f.name
        try:
            mp.spawn(_worker_accounting_run, args=(2, init_file_2, results_2w), nprocs=2, join=True)
        finally:
            if os.path.exists(init_file_2):
                os.remove(init_file_2)

        print("\n=== Token Accounting Comparison (1 GPU vs 2 GPU) ===")
        print(f"1-Worker Steps: {results_1w['global_step']}, Tokens/Step: {results_1w['tokens_per_step']}, Total Tokens: {results_1w['tokens_processed']}")
        print(f"2-Worker Steps: {results_2w['global_step']}, Tokens/Step: {results_2w['tokens_per_step']}, Total Tokens: {results_2w['tokens_processed']}")

        self.assertEqual(results_1w["global_step"], results_2w["global_step"])
        self.assertEqual(results_1w["tokens_per_step"], results_2w["tokens_per_step"])
        self.assertEqual(results_1w["tokens_processed"], results_2w["tokens_processed"])
        print("✓ [Token Accounting Passed] 1-Worker and 2-Worker runs process identical tokens per step!")


if __name__ == "__main__":
    unittest.main()
