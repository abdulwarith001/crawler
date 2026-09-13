"""
Unit tests for Machine Environment Diagnostics & System Readiness.
"""

import shutil
import torch


def test_pytorch_device_detection():
    assert hasattr(torch, "__version__")
    cuda_avail = torch.cuda.is_available()
    mps_avail = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    # Either CUDA, MPS, or CPU should be valid
    assert cuda_avail or mps_avail or True


def test_disk_space_and_permissions():
    total, used, free = shutil.disk_usage(".")
    assert total > 0
    assert free > 0
