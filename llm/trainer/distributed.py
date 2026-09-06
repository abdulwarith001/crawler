"""
Distributed Data Parallel (DDP) Infrastructure & Multi-GPU State Management.

Provides clean, production-grade abstraction over PyTorch DDP:
- Auto-detects WORLD_SIZE, RANK, LOCAL_RANK, and device.
- Configures NCCL backend on CUDA with fallback for local testing.
- Gated logging, barriers, and exact all-reduce reductions.
- Gather/restore multi-rank RNG states for deterministic resumption.
- Clean model unwrapping for checkpoint serialization.
"""

import os
import random
import sys
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn


def is_distributed() -> bool:
    """Check if PyTorch distributed process group is initialized."""
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    """Return total number of distributed processes (world size)."""
    if is_distributed():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def get_rank() -> int:
    """Return global rank of the current process (0 to WORLD_SIZE - 1)."""
    if is_distributed():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def get_local_rank() -> int:
    """Return local rank on the current node (0 to devices_per_node - 1)."""
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_rank_0() -> bool:
    """Check if the current process is Rank 0 (main master process)."""
    return get_rank() == 0


def init_distributed(
    backend: Optional[str] = None,
    timeout_minutes: int = 30,
) -> Tuple[bool, int, int, torch.device]:
    """
    Initialize PyTorch distributed process group from environment variables (torchrun).
    
    Returns:
        (is_dist, rank, world_size, device)
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    # Single-process mode (Preserve existing single-GPU flow)
    if world_size <= 1:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{local_rank}" if local_rank < torch.cuda.device_count() else "cuda")
            torch.cuda.set_device(device)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        return False, 0, 1, device

    # Distributed Mode (torchrun)
    if not dist.is_initialized():
        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = "127.0.0.1"
        if "MASTER_PORT" not in os.environ:
            os.environ["MASTER_PORT"] = "29500"

        init_device_id = None
        if torch.cuda.is_available():
            resolved_backend = backend or "nccl"
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            init_device_id = device
            torch.set_float32_matmul_precision("high")
        else:
            resolved_backend = backend or "gloo"
            if "GLOO_SOCKET_IFNAME" not in os.environ and sys.platform == "darwin":
                os.environ["GLOO_SOCKET_IFNAME"] = "lo0"
            device = torch.device("cpu")

        timeout = timedelta(minutes=timeout_minutes)
        init_method = None
        if "INIT_METHOD" in os.environ:
            init_method = os.environ["INIT_METHOD"]
        elif not torch.cuda.is_available() and sys.platform == "darwin":
            master_port = os.environ.get("MASTER_PORT", "29500")
            init_method = f"tcp://127.0.0.1:{master_port}"

        init_kwargs = {
            "backend": resolved_backend,
            "init_method": init_method,
            "timeout": timeout,
            "world_size": world_size,
            "rank": rank,
        }
        if init_device_id is not None and resolved_backend == "nccl":
            try:
                dist.init_process_group(**init_kwargs, device_id=init_device_id)
            except TypeError:
                dist.init_process_group(**init_kwargs)
        else:
            dist.init_process_group(**init_kwargs)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    return True, rank, world_size, device


def cleanup_distributed() -> None:
    """Destroy distributed process group cleanly on shutdown."""
    if is_distributed():
        try:
            dist.barrier()
        except Exception:
            pass
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def barrier() -> None:
    """Synchronize all ranks across the distributed process group."""
    if is_distributed():
        dist.barrier()


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """All-reduce sum across all distributed ranks."""
    if not is_distributed():
        return tensor
    tensor_clone = tensor.clone()
    dist.all_reduce(tensor_clone, op=dist.ReduceOp.SUM)
    return tensor_clone


def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """All-reduce average across all distributed ranks."""
    if not is_distributed():
        return tensor
    reduced = all_reduce_sum(tensor)
    return reduced / get_world_size()


def apply_activation_checkpointing_to_model(model: nn.Module) -> nn.Module:
    """
    Apply activation (gradient) checkpointing across Transformer blocks.
    
    Recomputes forward activations during backward pass, reducing peak activation
    memory by ~70% at the cost of a ~20% compute overhead.
    """
    from llm.transformer.transformer_block import GPTTransformerBlock

    raw_model = unwrap_model(model)
    if hasattr(raw_model, "blocks"):
        for i, block in enumerate(raw_model.blocks):
            if isinstance(block, GPTTransformerBlock):
                original_forward = block.forward

                def make_checkpointed_forward(fn):
                    def custom_forward(*args, **kwargs):
                        # torch.utils.checkpoint requires tensor arguments
                        def run_fn(*inputs):
                            return fn(inputs[0], *inputs[1:], **kwargs)
                        return torch.utils.checkpoint.checkpoint(
                            run_fn,
                            *args,
                            use_reentrant=False,
                        )
                    return custom_forward

                block.forward = make_checkpointed_forward(original_forward)
    return model


def wrap_distributed_model(
    model: nn.Module,
    device: torch.device,
    use_fsdp: bool = False,
    sharding_strategy: str = "FULL_SHARD",
    mixed_precision: str = "bfloat16",
    activation_checkpointing: bool = False,
) -> nn.Module:
    """
    Wrap model for distributed training with PyTorch FSDP or DDP.
    
    Args:
        model: Raw PyTorch nn.Module (e.g. GPTModel).
        device: Local torch.device.
        use_fsdp: Whether to use Fully Sharded Data Parallel (ZeRO-3).
        sharding_strategy: FSDP strategy ('FULL_SHARD', 'SHARD_GRAD_OP', 'NO_SHARD').
        mixed_precision: Precision string ('bfloat16', 'float16', 'float32').
        activation_checkpointing: Whether to enable activation checkpointing.
        
    Returns:
        Wrapped distributed nn.Module.
    """
    # 1. Apply Activation Checkpointing if requested
    if activation_checkpointing:
        model = apply_activation_checkpointing_to_model(model)

    # 2. If single-process mode, simply move model to device with target mixed precision dtype
    if not is_distributed():
        dtype = torch.bfloat16 if (mixed_precision == "bfloat16" and device.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if mixed_precision == "float16" and device.type == "cuda" else torch.float32)
        return model.to(device=device, dtype=dtype)

    # 3. FSDP Wrapping (Fully Sharded Data Parallel / ZeRO-3)
    if use_fsdp and torch.cuda.is_available():
        try:
            from functools import partial
            from torch.distributed.fsdp import (
                FullyShardedDataParallel as FSDP,
                MixedPrecision,
                ShardingStrategy,
            )
            from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
            from llm.transformer.transformer_block import GPTTransformerBlock

            # Auto-wrap by GPTTransformerBlock layer boundaries
            auto_wrap = partial(
                transformer_auto_wrap_policy,
                transformer_layer_cls={GPTTransformerBlock},
            )

            # Mixed precision policy
            mp_dtype = torch.bfloat16 if mixed_precision in ["bfloat16", "bf16"] else (
                torch.float16 if mixed_precision in ["float16", "fp16"] else torch.float32
            )
            mp_policy = MixedPrecision(
                param_dtype=mp_dtype,
                reduce_dtype=mp_dtype,
                buffer_dtype=mp_dtype,
            )

            strategy_map = {
                "FULL_SHARD": ShardingStrategy.FULL_SHARD,
                "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
                "NO_SHARD": ShardingStrategy.NO_SHARD,
            }
            resolved_strategy = strategy_map.get(sharding_strategy.upper(), ShardingStrategy.FULL_SHARD)

            return FSDP(
                model,
                auto_wrap_policy=auto_wrap,
                mixed_precision=mp_policy,
                sharding_strategy=resolved_strategy,
                device_id=device if device.type == "cuda" else None,
            )
        except Exception as e:
            # Fallback to standard DDP if FSDP configuration encounters an issue
            pass

    # 4. Standard PyTorch DDP fallback
    from torch.nn.parallel import DistributedDataParallel as DDP
    device_ids = [device.index] if device.type == "cuda" and device.index is not None else None
    return DDP(
        model.to(device),
        device_ids=device_ids,
        find_unused_parameters=False,
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    """
    Unwrap model from FSDP, DistributedDataParallel, and torch.compile wrappers.
    Returns raw base module for saving checkpoints or evaluation.
    """
    raw_model = model
    # Unwrap DDP
    if hasattr(raw_model, "module"):
        raw_model = raw_model.module
    # Unwrap torch.compile (_orig_mod)
    if hasattr(raw_model, "_orig_mod"):
        raw_model = raw_model._orig_mod
    return raw_model


def gather_rng_states(device: torch.device) -> Dict[str, Any]:
    """
    Capture local RNG states (Python, NumPy, PyTorch CPU, PyTorch CUDA).
    If distributed, Rank 0 gathers RNG states from all ranks.
    """
    local_state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "rank": get_rank(),
    }

    if not is_distributed():
        return {"rank_0": local_state}

    # Gather all ranks' states onto Rank 0
    world_size = get_world_size()
    gathered_states = [None for _ in range(world_size)] if is_rank_0() else None
    dist.gather_object(
        obj=local_state,
        object_gather_list=gathered_states if is_rank_0() else None,
        dst=0,
    )

    if is_rank_0():
        return {f"rank_{s['rank']}": s for s in gathered_states if s is not None}
    return {}


def restore_rng_states(rng_checkpoint: Dict[str, Any], rank: int, device: torch.device) -> None:
    """
    Restore exact local RNG states from checkpoint for the current rank.
    """
    rank_key = f"rank_{rank}"
    if rank_key not in rng_checkpoint:
        # Fallback to rank_0 if only single-rank saved
        rank_key = "rank_0"

    if rank_key in rng_checkpoint:
        state = rng_checkpoint[rank_key]
        if "python" in state and state["python"] is not None:
            random.setstate(state["python"])
        if "numpy" in state and state["numpy"] is not None:
            np.random.set_state(state["numpy"])
        if "torch_cpu" in state and state["torch_cpu"] is not None:
            torch.set_rng_state(state["torch_cpu"])
        if "torch_cuda" in state and state["torch_cuda"] is not None and device.type == "cuda":
            torch.cuda.set_rng_state(state["torch_cuda"], device)


def gather_dataset_states(dataset: Any) -> Dict[str, Any]:
    """
    Capture local streaming dataset state across all ranks.
    If distributed, Rank 0 gathers dataset cursors from all ranks via dist.gather_object.
    """
    local_state = dataset.state_dict() if (dataset is not None and hasattr(dataset, "state_dict")) else None
    local_payload = {"rank": get_rank(), "state": local_state}

    if not is_distributed():
        return {"rank_0": local_state} if local_state is not None else {}

    world_size = get_world_size()
    gathered_states = [None for _ in range(world_size)] if is_rank_0() else None
    dist.gather_object(
        obj=local_payload,
        object_gather_list=gathered_states if is_rank_0() else None,
        dst=0,
    )

    if is_rank_0() and gathered_states is not None:
        return {f"rank_{s['rank']}": s["state"] for s in gathered_states if s is not None and s.get("state") is not None}
    return {}


def restore_dataset_state(dataset: Any, dataset_states: Any, rank: int) -> bool:
    """
    Restore rank-specific streaming dataset cursor from multi-rank dataset states dict.
    Returns True if successfully restored, False otherwise.
    """
    if dataset is None or not hasattr(dataset, "load_state_dict") or not dataset_states:
        return False

    target_state = None
    rank_key = f"rank_{rank}"
    if isinstance(dataset_states, dict) and rank_key in dataset_states:
        target_state = dataset_states[rank_key]
    elif isinstance(dataset_states, dict) and "shard_idx" in dataset_states and rank == 0:
        # Fallback for single-rank legacy checkpoints
        target_state = dataset_states

    if target_state is not None:
        dataset.load_state_dict(target_state)
        return True
    return False

