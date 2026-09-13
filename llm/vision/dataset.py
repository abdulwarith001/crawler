"""
Multimodal Dataset and Image Preprocessing Module for Nylon Vision.

Provides:
1. ImagePreprocessor: Resizes, centers, and normalizes images into standardized [3, 384, 384] tensors.
2. MultimodalDataset: PyTorch Dataset loading paired image-conversation records (JSON/JSONL).
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from PIL import Image
except ImportError:
    Image = None


class ImagePreprocessor:
    """
    Standardized image preprocessor for SigLIP-Base (384x384 resolution).
    """

    def __init__(self, image_size: int = 384) -> None:
        self.image_size = image_size
        # SigLIP standard normalization: mean=0.5, std=0.5 maps [0, 1] to [-1, 1]
        self.mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
        self.std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)

    def __call__(self, img_or_path: Any) -> torch.Tensor:
        """Call method routing to preprocess_file or preprocess_pil."""
        if isinstance(img_or_path, str):
            return self.preprocess_file(img_or_path)
        return self.preprocess_pil(img_or_path)

    def preprocess_pil(self, img: Any) -> torch.Tensor:
        """
        Preprocesses a PIL Image into a normalized [3, H, W] PyTorch float tensor.
        """
        if img.mode != "RGB":
            img = img.convert("RGB")

        # High-quality bicubic resize
        img_resized = img.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)

        # Convert to float tensor in [0, 1]
        np_img = np.array(img_resized, dtype=np.uint8)
        img_tensor = torch.from_numpy(np_img).float().permute(2, 0, 1) / 255.0

        # Normalize to [-1, 1]
        normalized = (img_tensor - self.mean) / self.std
        return normalized

    def preprocess_file(self, image_path: str) -> torch.Tensor:
        """
        Loads an image from disk and preprocesses it.
        """
        if Image is None:
            raise ImportError("Pillow is required for image preprocessing. Install with `pip install Pillow`.")
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at path: {image_path}")

        with Image.open(image_path) as img:
            return self.preprocess_pil(img)


class MultimodalDataset(Dataset):
    """
    Dataset for multimodal image-conversation samples.

    Expects records in the format:
    {
        "id": "sample_001",
        "image": "path/to/image.jpg" (optional),
        "conversations": [
            {"role": "user", "content": "<image>\nWhat does this diagram show?"},
            {"role": "assistant", "content": "The diagram illustrates..."}
        ]
    }
    """

    def __init__(
        self,
        data_source: Union[str, List[Dict[str, Any]]],
        tokenizer: Any,
        image_dir: Optional[str] = None,
        image_size: int = 384,
        max_seq_length: int = 2048,
        num_visual_tokens: int = 144,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.image_dir = image_dir or ""
        self.max_seq_length = max_seq_length
        self.num_visual_tokens = num_visual_tokens
        self.preprocessor = ImagePreprocessor(image_size=image_size)

        if isinstance(data_source, str):
            self.samples = self._load_from_file(data_source)
        else:
            self.samples = data_source

    def _load_from_file(self, path: str) -> List[Dict[str, Any]]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Multimodal dataset file not found: {path}")

        records = []
        if path.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        else:
            with open(path, "r", encoding="utf-8") as f:
                records = json.load(f)
        return records

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]

        # 1. Load and preprocess image if present
        image_tensor = None
        has_image = False
        image_file = item.get("image")
        if image_file is not None:
            if isinstance(image_file, str):
                full_path = os.path.join(self.image_dir, image_file) if self.image_dir else image_file
                if os.path.exists(full_path):
                    image_tensor = self.preprocessor.preprocess_file(full_path)
                    has_image = True
            elif isinstance(image_file, torch.Tensor):
                image_tensor = image_file
                has_image = True

        # 2. Tokenize conversational turns and construct label masks
        # Format:
        # User: <image>\nWhat is this?\n\nAssistant: It is a chart.<eos>\n\n
        conversations = item.get("conversations", [])
        input_ids = []
        labels = []
        image_insert_indices = []

        for turn in conversations:
            role = turn.get("role", turn.get("from", "")).lower().strip()
            content = turn.get("content", turn.get("value", "")).strip()

            if role in ("user", "human"):
                # Check for <image> tag
                if "<image>" in content and has_image:
                    parts = content.split("<image>")
                    prefix_text = f"User: {parts[0]}"
                    suffix_text = f"{parts[1]}\n\n"

                    prefix_ids = self.tokenizer.encode(prefix_text, allowed_special=True)
                    suffix_ids = self.tokenizer.encode(suffix_text, allowed_special=True)

                    # Record the exact insertion position of the visual tokens
                    insert_idx = len(input_ids) + len(prefix_ids)
                    image_insert_indices.append(insert_idx)

                    # All user prompt tokens are masked out (-100)
                    input_ids.extend(prefix_ids)
                    labels.extend([-100] * len(prefix_ids))

                    input_ids.extend(suffix_ids)
                    labels.extend([-100] * len(suffix_ids))
                else:
                    user_text = f"User: {content}\n\n"
                    turn_ids = self.tokenizer.encode(user_text, allowed_special=True)
                    input_ids.extend(turn_ids)
                    labels.extend([-100] * len(turn_ids))

            elif role in ("assistant", "gpt"):
                assistant_text = f"Assistant: {content}<eos>\n\n"
                turn_ids = self.tokenizer.encode(assistant_text, allowed_special=True)

                # Compute header length to mask out "Assistant: "
                header_ids = self.tokenizer.encode("Assistant: ", allowed_special=True)
                header_len = len(header_ids)

                input_ids.extend(turn_ids)
                # Header is masked with -100; actual response tokens are active for cross-entropy
                turn_labels = [-100] * header_len + turn_ids[header_len:]
                labels.extend(turn_labels)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "image": image_tensor,
            "image_insert_indices": image_insert_indices,
            "has_image": has_image,
        }
