"""
Ingestor module supporting streaming from local crawler JSONL files (src/) and HuggingFace datasets.
"""

import glob
import json
import os
from typing import Any, Dict, Iterator, List, Optional


class LocalCorpusIngestor:
    """
    Ingests cleaned JSONL or text document streams from local directories or TypeScript crawler outputs.
    """

    def __init__(self, input_path: str) -> None:
        self.input_path = input_path
        self.files: List[str] = []

        if os.path.isfile(input_path):
            self.files = [input_path]
        elif os.path.isdir(input_path):
            self.files = sorted(glob.glob(os.path.join(input_path, "*.jsonl")) + glob.glob(os.path.join(input_path, "*.json")))
            if not self.files:
                self.files = sorted(glob.glob(os.path.join(input_path, "*.txt")))
        else:
            self.files = sorted(glob.glob(input_path))

    def stream_documents(self) -> Iterator[Dict[str, Any]]:
        """
        Yield document dictionaries: {"text": ..., "metadata": ...}
        """
        for filepath in self.files:
            if filepath.endswith(".jsonl"):
                with open(filepath, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                data = json.loads(line)
                                text = data.get("text") or data.get("content") or data.get("code") or ""
                                meta = {k: v for k, v in data.items() if k not in ("text", "content", "code")}
                                if text:
                                    yield {"text": text, "metadata": meta, "source_file": filepath}
                            except json.JSONDecodeError:
                                continue
            elif filepath.endswith(".json"):
                with open(filepath, "r", encoding="utf-8") as f:
                    try:
                        data = json.load(f)
                        if isinstance(data, list):
                            for item in data:
                                text = item.get("text") or item.get("content") or ""
                                if text:
                                    yield {"text": text, "metadata": item, "source_file": filepath}
                        elif isinstance(data, dict):
                            text = data.get("text") or data.get("content") or ""
                            if text:
                                yield {"text": text, "metadata": data, "source_file": filepath}
                    except json.JSONDecodeError:
                        continue
            else:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                    if content:
                        yield {"text": content, "metadata": {}, "source_file": filepath}


class HuggingFaceStreamIngestor:
    """
    Adapter for streaming HuggingFace datasets without downloading full multi-terabyte datasets to disk.
    """

    def __init__(
        self,
        dataset_name: str,
        subset: Optional[str] = None,
        split: str = "train",
        text_column: str = "text",
    ) -> None:
        self.dataset_name = dataset_name
        self.subset = subset
        self.split = split
        self.text_column = text_column

    def stream_documents(self) -> Iterator[Dict[str, Any]]:
        """
        Stream documents from HuggingFace dataset in iterable streaming mode.
        """
        try:
            from datasets import load_dataset
            token = os.getenv("HF_TOKEN")
            kwargs = {"split": self.split, "streaming": True}
            if self.subset:
                kwargs["name"] = self.subset
            if token:
                kwargs["token"] = token
            if "the-stack-dedup" in self.dataset_name and self.subset:
                kwargs["data_dir"] = f"data/{self.subset.lower()}"
                kwargs.pop("name", None)

            ds = load_dataset(self.dataset_name, **kwargs)
            for item in ds:
                text = item.get(self.text_column) or item.get("content") or item.get("code") or ""
                if text:
                    yield {"text": text, "metadata": item, "dataset": self.dataset_name}
        except ImportError:
            raise ImportError(
                "HuggingFace datasets package not installed. Run: pip install datasets"
            )
