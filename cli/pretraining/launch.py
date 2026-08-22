#!/usr/bin/env python3
"""
Production Multi-GPU DDP Launcher with clean signal handling and cosmetic suppression.
Wraps PyTorch Distributed Elastic Launcher (`torchrun`) to suppress internal launcher tracebacks on Ctrl+C.
"""

import os
import sys
import torch

# Ensure repository root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def main():
    # Detect available GPUs
    nproc = "gpu"
    if not torch.cuda.is_available():
        nproc = "1"

    # Forward all arguments to train.py
    train_script = os.path.join(os.path.dirname(__file__), "train.py")
    
    # Construct torchrun elastic arguments
    torchrun_args = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={nproc}",
        train_script,
    ] + sys.argv[1:]

    from torch.distributed.run import main as torchrun_main
    sys.argv = torchrun_args

    try:
        torchrun_main()
    except KeyboardInterrupt:
        # Clean exit on Ctrl+C without launcher traceback
        sys.exit(0)
    except Exception as e:
        # If it's a known torchrun SignalException, exit cleanly
        if "SignalException" in type(e).__name__ or "signal: 2" in str(e):
            sys.exit(0)
        raise e


if __name__ == "__main__":
    main()
