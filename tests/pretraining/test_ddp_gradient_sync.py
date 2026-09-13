"""
Multi-process test verifying that PyTorch DDP properly synchronizes gradients across ranks.
Supports both direct pytest/unittest execution via multiprocessing.spawn and torchrun.
"""

import os
import sys
import unittest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from llm.trainer.distributed import get_rank, get_world_size, init_distributed, cleanup_distributed


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


def _worker_sync_test(rank: int, world_size: int, init_file: str):
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["INIT_METHOD"] = f"file://{init_file}"

    is_dist, rank, world_size, device = init_distributed(backend="gloo")

    torch.manual_seed(42)
    model = TinyModel().to(device)

    # Wrap model with DDP
    device_ids = [rank] if device.type == "cuda" else None
    ddp_model = torch.nn.parallel.DistributedDataParallel(model, device_ids=device_ids)

    # Generate rank-specific input data
    torch.manual_seed(100 + rank)
    inputs = torch.randn(8, 32, device=device)
    targets = torch.randint(0, 10, (8,), device=device)

    loss_fn = nn.CrossEntropyLoss()
    outputs = ddp_model(inputs)
    loss = loss_fn(outputs, targets)
    loss.backward()

    # Gather Rank 1 gradients to Rank 0 for numerical equivalence validation
    for name, param in ddp_model.named_parameters():
        if param.grad is not None:
            local_grad = param.grad.detach().clone().cpu()
            grad_list = [torch.zeros_like(local_grad) for _ in range(world_size)] if rank == 0 else None
            dist.gather(local_grad, grad_list if rank == 0 else None, dst=0)

            if rank == 0:
                grad_r0 = grad_list[0]
                grad_r1 = grad_list[1]
                # Invariant: DDP produces numerically equivalent synchronized gradients across ranks
                torch.testing.assert_close(
                    grad_r0,
                    grad_r1,
                    rtol=1e-5,
                    atol=1e-6,
                    msg=f"Gradient synchronization mismatch on parameter '{name}'",
                )

    if rank == 0:
        print("✓ [DDP Verification Passed] All parameter gradients across Rank 0 and Rank 1 are numerically identical!")

    cleanup_distributed()


class TestDDPGradientSync(unittest.TestCase):
    def test_2_process_gradient_sync(self):
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False) as f:
            init_file = f.name

        try:
            mp.spawn(_worker_sync_test, args=(2, init_file), nprocs=2, join=True)
        finally:
            if os.path.exists(init_file):
                os.remove(init_file)


if __name__ == "__main__":
    unittest.main()
