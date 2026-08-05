"""
DevicePrefetcher module for overlapping CPU data loading with GPU/MPS computation.
"""

from typing import Any, Iterator, Optional, Union
import torch

from .batch import Batch
from .dataloader import GPTDataLoader


class DevicePrefetcher:
    """
    DevicePrefetcher for asynchronous non-blocking host-to-device transfers.
    
    Responsibilities:
    - Wraps a GPTDataLoader instance.
    - Non-blockingly transfers batch tensors to CPU, Apple MPS, or NVIDIA CUDA devices.
    - Overlaps CPU data loading with GPU/MPS tensor computation.
    - Exposes clean iterator interface without altering DataLoader APIs.
    """

    def __init__(
        self,
        loader: GPTDataLoader,
        device: Union[str, torch.device] = "auto",
    ) -> None:
        """
        Initialize DevicePrefetcher.
        
        Args:
            loader: GPTDataLoader instance.
            device: Destination torch.device or string ('auto', 'cuda', 'mps', 'cpu').
        """
        self.loader = loader
        
        if isinstance(device, str):
            if device == "auto":
                from .config import auto_detect_device
                device = auto_detect_device()
            self.device = torch.device(device)
        else:
            self.device = device

        self.is_cuda = self.device.type == "cuda"
        self.is_mps = self.device.type == "mps"

    def __iter__(self) -> Iterator[Batch]:
        """
        Iterate over batches, prefetching next batch non-blockingly to target device.
        """
        loader_iter = iter(self.loader)
        
        # Initialize CUDA stream if running on CUDA target
        stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None

        next_batch: Optional[Batch] = None

        def prefetch_next() -> Optional[Batch]:
            try:
                raw_batch = next(loader_iter)
            except StopIteration:
                return None

            if self.is_cuda and stream is not None:
                with torch.cuda.stream(stream):
                    return raw_batch.to(self.device, non_blocking=True)
            else:
                # MPS or CPU non-blocking transfer
                return raw_batch.to(self.device, non_blocking=True)

        # Prefetch first batch
        next_batch = prefetch_next()

        while next_batch is not None:
            if self.is_cuda and stream is not None:
                torch.cuda.current_stream(device=self.device).wait_stream(stream)

            current_batch = next_batch
            # Asynchronously prefetch next batch while model processes current_batch
            next_batch = prefetch_next()
            yield current_batch

    def __len__(self) -> int:
        """Return total number of batches in loader."""
        return len(self.loader)
