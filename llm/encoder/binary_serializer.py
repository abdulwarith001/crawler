"""
Buffered Binary Serializer for writing token ID streams to binary dataset files.
"""

import os
import struct
from typing import List, Optional

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


class BinarySerializer:
    """
    Buffered binary serializer for writing token ID streams to disk.
    
    Responsibilities:
    - Dynamically selects uint16 (if vocab_size < 65,536) or uint32 (if vocab_size >= 65,536).
    - Buffers token IDs in memory until buffer_size threshold is reached.
    - Flushes binary chunks incrementally to disk.
    - Guarantees constant memory consumption regardless of file size.
    """

    def __init__(
        self,
        file_path: str,
        vocab_size: int,
        buffer_size: int = 1_000_000,
    ) -> None:
        """
        Initialize BinarySerializer.
        
        Args:
            file_path: Destination binary file path (e.g., 'data/train.bin').
            vocab_size: Total vocabulary size used to determine uint16 vs uint32 datatype.
            buffer_size: Maximum number of token IDs to buffer before writing to disk.
        """
        self.file_path = file_path
        self.vocab_size = vocab_size
        self.buffer_size = buffer_size

        # Choose uint16 (2 bytes per token) or uint32 (4 bytes per token)
        if vocab_size < 65536:
            self.dtype_str = "uint16"
            self.bytes_per_token = 2
            self._struct_code = "H"
        else:
            self.dtype_str = "uint32"
            self.bytes_per_token = 4
            self._struct_code = "I"

        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        self._file = open(file_path, "wb")

        self.buffer: List[int] = []
        self.written_tokens_count: int = 0

    def write_tokens(self, tokens: List[int]) -> None:
        """
        Append tokens to the internal buffer and automatically flush when buffer fills.
        
        Args:
            tokens: List of integer token IDs.
        """
        if not tokens:
            return

        self.buffer.extend(tokens)
        if len(self.buffer) >= self.buffer_size:
            self.flush()

    def flush(self) -> None:
        """
        Flush the buffered token IDs to disk in binary format.
        """
        if not self.buffer:
            return

        token_count = len(self.buffer)
        
        if HAS_NUMPY:
            dtype = np.uint16 if self.dtype_str == "uint16" else np.uint32
            arr = np.array(self.buffer, dtype=dtype)
            self._file.write(arr.tobytes())
        else:
            # Native fallback using C struct packing
            fmt = f"<{token_count}{self._struct_code}"
            self._file.write(struct.pack(fmt, *self.buffer))

        self._file.flush()
        self.written_tokens_count += token_count
        self.buffer.clear()

    def close(self) -> None:
        """
        Flush any remaining buffered tokens and close the underlying binary file.
        """
        self.flush()
        if not self._file.closed:
            self._file.close()

    @property
    def total_bytes_written(self) -> int:
        """Total binary bytes written to disk."""
        return self.written_tokens_count * self.bytes_per_token

    def __enter__(self) -> "BinarySerializer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
