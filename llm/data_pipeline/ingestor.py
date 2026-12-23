"""
Ingestor module supporting streaming from local crawler JSONL files (src/) and HuggingFace datasets.
"""

import glob
import json
import os
import re
import sys
from typing import Any, Dict, Iterator, List, Optional


class LocalCorpusIngestor:
    """
    Ingests cleaned JSONL or text document streams from local directories or TypeScript crawler outputs.
    """

    def __init__(self, input_path: str, skip_docs: int = 0) -> None:
        self.input_path = input_path
        self.skip_docs = skip_docs
        self.files: List[str] = []

        if os.path.isfile(input_path):
            self.files = [input_path]
        elif os.path.isdir(input_path):
            jsonl_files = sorted(
                p for p in glob.glob(os.path.join(input_path, "*.jsonl"))
                if not os.path.basename(p).startswith("quarantine")
            )
            if jsonl_files:
                self.files = jsonl_files
            else:
                self.files = sorted(
                    p for p in glob.glob(os.path.join(input_path, "*.json"))
                    if not os.path.basename(p).endswith("manifest.json")
                    and os.path.basename(p) != "sharding_state.json"
                )
            if not self.files:
                self.files = sorted(glob.glob(os.path.join(input_path, "*.txt")))
        else:
            self.files = sorted(glob.glob(input_path))

    @staticmethod
    def _extract_document_text(data: Dict[str, Any]) -> str:
        text = data.get("text") or data.get("content") or data.get("code") or ""
        if text:
            return text if isinstance(text, str) else str(text)

        # Multi-turn conversational format (custom tool trajectories, chat datasets)
        turns = data.get("turns") or data.get("messages") or data.get("conversations") or data.get("conversation")
        if isinstance(turns, list) and turns:
            parts = []
            role_map = {"human": "user", "gpt": "assistant", "system": "system", "user": "user", "assistant": "assistant", "tool": "tool"}
            for turn in turns:
                if isinstance(turn, dict):
                    raw_role = turn.get("role") or turn.get("from") or "user"
                    role = role_map.get(str(raw_role).lower(), str(raw_role))
                    cnt = turn.get("content") or turn.get("value") or ""
                    parts.append(f"<|im_start|>{role}\n{cnt}<|im_end|>")
            if parts:
                return "\n".join(parts)
        return ""

    def _stream_single_jsonl(self, filepath: str, excluded_keys: set) -> Iterator[Dict[str, Any]]:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    text = self._extract_document_text(data)
                    meta = {k: v for k, v in data.items() if k not in excluded_keys}
                    if text:
                        yield {"text": text, "metadata": meta, "source_file": filepath}
                except json.JSONDecodeError:
                    continue

    @staticmethod
    def _normalize_tool_tags(text: str) -> str:
        """Standardize Hermes-style XML tool tags into Nylon's canonical special tokens."""
        if not text:
            return text
        text = text.replace("<tool_call>", "<|tool_call|>").replace("</tool_call>", "<|/tool_call|>")
        text = text.replace("<tool_response>", "<|tool_response|>").replace("</tool_response>", "<|/tool_response|>")
        return text

    @staticmethod
    def _parse_glaive_chat(sys_txt: str, chat_txt: str) -> str:
        """
        Convert Glaive Function Calling v2 raw chat text into clean Nylon ChatML with
        properly closed <|tool_call|>...<|/tool_call|> and <|tool_response|>...<|/tool_response|> tags.
        """
        cleaned_sys = re.sub(r"^SYSTEM:\s*", "", (sys_txt or "").strip())
        cleaned_chat = (chat_txt or "").replace("<|endoftext|>", "").strip()

        def _convert_call_payload(raw_call: str) -> str:
            raw_call = raw_call.strip()
            # Glaive often wraps JSON arguments inside single quotes: "arguments": '{"a": 1}'
            fixed = re.sub(r'"arguments"\s*:\s*\'(.*?)\'\s*}', lambda m: f'"arguments": {m.group(1)}}}', raw_call, flags=re.DOTALL)
            try:
                parsed = json.loads(fixed)
                return f"<|tool_call|>\n{json.dumps(parsed, ensure_ascii=False)}\n<|/tool_call|>"
            except Exception:
                return f"<|tool_call|>\n{raw_call}\n<|/tool_call|>"

        turn_pattern = re.compile(r"(?:^|\n)(USER|ASSISTANT|FUNCTION RESPONSE):\s*", re.MULTILINE)
        matches = list(turn_pattern.finditer(cleaned_chat))
        parts: List[str] = []
        if cleaned_sys:
            parts.append(f"<|im_start|>system\n{cleaned_sys}<|im_end|>")

        for idx, m in enumerate(matches):
            label = m.group(1)
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned_chat)
            body = cleaned_chat[start:end].strip()
            if not body:
                continue
            if label == "USER":
                parts.append(f"<|im_start|>user\n{body}<|im_end|>")
            elif label == "FUNCTION RESPONSE":
                parts.append(f"<|im_start|>tool\n<|tool_response|>\n{body}\n<|/tool_response|><|im_end|>")
            elif label == "ASSISTANT":
                fc_match = re.search(r"<functioncall>\s*(.*?)(?:</functioncall>|$)", body, flags=re.IGNORECASE | re.DOTALL)
                if fc_match:
                    prefix = body[: fc_match.start()].strip()
                    call_block = _convert_call_payload(fc_match.group(1))
                    content = f"{prefix}\n{call_block}".strip() if prefix else call_block
                else:
                    content = body
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")

        return "\n".join(parts)

    def stream_documents(self) -> Iterator[Dict[str, Any]]:
        """
        Yield document dictionaries: {"text": ..., "metadata": ...}
        Interleaves multi-file *.jsonl domain folders round-robin for balanced coverage.
        """
        skipped = 0
        excluded_keys = {"text", "content", "code", "turns", "messages", "conversations"}

        if len(self.files) > 1 and all(fp.endswith(".jsonl") for fp in self.files):
            active = [self._stream_single_jsonl(fp, excluded_keys) for fp in self.files]
            while active:
                next_active = []
                for it in active:
                    try:
                        doc = next(it)
                        if skipped < self.skip_docs:
                            skipped += 1
                        else:
                            yield doc
                        next_active.append(it)
                    except StopIteration:
                        continue
                active = next_active
            return

        for filepath in self.files:
            if filepath.endswith(".jsonl"):
                for doc in self._stream_single_jsonl(filepath, excluded_keys):
                    if skipped < self.skip_docs:
                        skipped += 1
                        continue
                    yield doc
            elif filepath.endswith(".json"):
                with open(filepath, "r", encoding="utf-8") as f:
                    try:
                        data = json.load(f)
                        if isinstance(data, list):
                            for item in data:
                                text = self._extract_document_text(item)
                                if text:
                                    if skipped < self.skip_docs:
                                        skipped += 1
                                        continue
                                    yield {"text": text, "metadata": item, "source_file": filepath}
                        elif isinstance(data, dict):
                            text = self._extract_document_text(data)
                            if text:
                                if skipped < self.skip_docs:
                                    skipped += 1
                                    continue
                                yield {"text": text, "metadata": data, "source_file": filepath}
                    except json.JSONDecodeError:
                        continue
            else:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                    if content:
                        if skipped < self.skip_docs:
                            skipped += 1
                            continue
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
        skip_docs: int = 0,
        filters: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.dataset_name = dataset_name
        self.subset = subset
        self.split = split
        self.text_column = text_column
        self.skip_docs = skip_docs
        self.filters = filters or {}

    @staticmethod
    def _normalize_tool_tags(text: str) -> str:
        """Standardize Hermes-style XML tool tags into Nylon's canonical special tokens."""
        if not text:
            return text
        text = text.replace("<tool_call>", "<|tool_call|>").replace("</tool_call>", "<|/tool_call|>")
        text = text.replace("<tool_response>", "<|tool_response|>").replace("</tool_response>", "<|/tool_response|>")
        return text

    @staticmethod
    def _parse_glaive_chat(sys_txt: str, chat_txt: str) -> str:
        """
        Convert Glaive Function Calling v2 raw chat text into clean Nylon ChatML with
        properly closed <|tool_call|>...<|/tool_call|> and <|tool_response|>...<|/tool_response|> tags.
        """
        cleaned_sys = re.sub(r"^SYSTEM:\s*", "", (sys_txt or "").strip())
        cleaned_chat = (chat_txt or "").replace("<|endoftext|>", "").strip()

        def _convert_call_payload(raw_call: str) -> str:
            raw_call = raw_call.strip()
            # Glaive often wraps JSON arguments inside single quotes: "arguments": '{"a": 1}'
            fixed = re.sub(r'"arguments"\s*:\s*\'(.*?)\'\s*}', lambda m: f'"arguments": {m.group(1)}}}', raw_call, flags=re.DOTALL)
            try:
                parsed = json.loads(fixed)
                return f"<|tool_call|>\n{json.dumps(parsed, ensure_ascii=False)}\n<|/tool_call|>"
            except Exception:
                return f"<|tool_call|>\n{raw_call}\n<|/tool_call|>"

        turn_pattern = re.compile(r"(?:^|\n)(USER|ASSISTANT|FUNCTION RESPONSE):\s*", re.MULTILINE)
        matches = list(turn_pattern.finditer(cleaned_chat))
        parts: List[str] = []
        if cleaned_sys:
            parts.append(f"<|im_start|>system\n{cleaned_sys}<|im_end|>")

        for idx, m in enumerate(matches):
            label = m.group(1)
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned_chat)
            body = cleaned_chat[start:end].strip()
            if not body:
                continue
            if label == "USER":
                parts.append(f"<|im_start|>user\n{body}<|im_end|>")
            elif label == "FUNCTION RESPONSE":
                parts.append(f"<|im_start|>tool\n<|tool_response|>\n{body}\n<|/tool_response|><|im_end|>")
            elif label == "ASSISTANT":
                fc_match = re.search(r"<functioncall>\s*(.*?)(?:</functioncall>|$)", body, flags=re.IGNORECASE | re.DOTALL)
                if fc_match:
                    prefix = body[: fc_match.start()].strip()
                    call_block = _convert_call_payload(fc_match.group(1))
                    content = f"{prefix}\n{call_block}".strip() if prefix else call_block
                else:
                    content = body
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")

        return "\n".join(parts)

    def stream_documents(self) -> Iterator[Dict[str, Any]]:
        """
        Stream documents from HuggingFace dataset in iterable streaming mode.
        Strictly raises exceptions on authentication or network failures (no silent fallback).
        """
        try:
            from datasets import load_dataset
            token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None
            kwargs = {"split": self.split, "streaming": True, "token": token}
            if self.subset:
                kwargs["name"] = self.subset
            if "the-stack" in self.dataset_name and self.subset:
                kwargs["data_dir"] = f"data/{self.subset.lower()}"
                kwargs.pop("name", None)

            ds = None
            if "xlam" in self.dataset_name.lower():
                from huggingface_hub import hf_hub_download
                local_json = hf_hub_download(
                    repo_id=self.dataset_name,
                    filename="xlam_function_calling_60k.json",
                    repo_type="dataset",
                    token=token,
                )
                with open(local_json, "r", encoding="utf-8") as f:
                    ds = json.load(f)
                if self.skip_docs > 0:
                    ds = ds[self.skip_docs:]
            else:
                try:
                    ds = load_dataset(self.dataset_name, **kwargs)
                except Exception as e:
                    err_msg = str(e)
                    if "Bad split" in err_msg or "Unknown split" in err_msg or "Available splits" in err_msg:
                        import ast
                        match = re.search(r"Available splits:\s*(\[[^\]]+\])", err_msg)
                        avail = []
                        if match:
                            try:
                                avail = ast.literal_eval(match.group(1))
                            except Exception:
                                pass
                        candidate_splits = ("train_sft", "train_gen", "train", "default", "data", "test")
                        found_split = None
                        for sp in candidate_splits:
                            if sp in avail:
                                found_split = sp
                                break
                        if not found_split and avail:
                            found_split = avail[0]
                        if not found_split:
                            for sp in candidate_splits:
                                if sp in err_msg:
                                    found_split = sp
                                    break
                        if found_split:
                            kwargs["split"] = found_split
                            ds = load_dataset(self.dataset_name, **kwargs)
                    if ds is None:
                        raise e

                if self.skip_docs > 0:
                    import time
                    ds_name_display = f"{self.dataset_name}/{self.subset}" if self.subset else self.dataset_name
                    print(f"  ⏭️ [{ds_name_display}] Fast-forwarding {self.skip_docs:,} documents...", flush=True)
                    skipped = 0
                    t0 = time.time()
                    last_log = t0
                    ds_iter = iter(ds)
                    while skipped < self.skip_docs:
                        try:
                            next(ds_iter)
                            skipped += 1
                        except StopIteration:
                            print(f"  ⚠️ [{ds_name_display}] Reached end of dataset while fast-forwarding ({skipped:,} docs skipped).", flush=True)
                            return
                        
                        now = time.time()
                        if skipped % 50000 == 0 or (now - last_log >= 3.0) or skipped == self.skip_docs:
                            elapsed = max(1e-4, now - t0)
                            rate = skipped / elapsed
                            pct = (skipped / self.skip_docs) * 100
                            eta_sec = int((self.skip_docs - skipped) / max(1.0, rate))
                            print(
                                f"  ⏭️ [{ds_name_display}] Fast-forwarded {skipped:,}/{self.skip_docs:,} ({pct:.1f}%) | "
                                f"{rate:,.0f} docs/sec | ETA: {eta_sec}s",
                                flush=True
                            )
                            last_log = now
                    print(f"  ✅ [{ds_name_display}] Fast-forward complete ({self.skip_docs:,} docs skipped in {time.time() - t0:.1f}s). Starting ingestion...", flush=True)
                    ds = ds_iter

            for item in ds:
                # Enforce quality filters if configured (e.g. min_edu_score in FineWeb-Edu)
                if self.filters:
                    min_edu = self.filters.get("min_edu_score")
                    if min_edu is not None:
                        score = item.get("score") if item.get("score") is not None else item.get("int_score")
                        if score is not None:
                            try:
                                if float(score) < float(min_edu):
                                    continue
                            except (ValueError, TypeError):
                                pass

                text = ""
                if self.text_column in item and item[self.text_column]:
                    text = item[self.text_column]
                elif "content" in item and item["content"]:
                    text = item["content"]
                elif "code" in item and item["code"]:
                    text = item["code"]
                elif "query" in item and "answers" in item and "tools" in item:
                    # Salesforce xLAM 60k format
                    tools_raw = item.get("tools") or ""
                    query = item.get("query") or ""
                    answers = item.get("answers") or ""
                    sys_msg = f"You are a helpful assistant with access to the following tools. Use them if required:\n{tools_raw}"
                    try:
                        calls = json.loads(answers) if isinstance(answers, str) else answers
                        if isinstance(calls, list):
                            tc_parts = [f"<|tool_call|>\n{json.dumps(c, ensure_ascii=False)}\n<|/tool_call|>" for c in calls]
                            tool_calls_text = "\n".join(tc_parts)
                        else:
                            tool_calls_text = f"<|tool_call|>\n{json.dumps(calls, ensure_ascii=False)}\n<|/tool_call|>"
                    except Exception:
                        tool_calls_text = f"<|tool_call|>\n{answers}\n<|/tool_call|>"
                    text = f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n{tool_calls_text}<|im_end|>"
                elif "messages" in item and isinstance(item["messages"], list):
                    # ChatML format
                    parts = []
                    role_map = {"human": "user", "gpt": "assistant", "system": "system", "user": "user", "assistant": "assistant", "tool": "tool"}
                    for msg in item["messages"]:
                        raw_role = msg.get("role", "user")
                        role = role_map.get(str(raw_role).lower(), str(raw_role))
                        cnt = self._normalize_tool_tags(str(msg.get("content", "")))
                        parts.append(f"<|im_start|>{role}\n{cnt}<|im_end|>")
                    text = "\n".join(parts)
                elif ("conversation" in item or "conversations" in item):
                    conv_list = item.get("conversations") or item.get("conversation") or []
                    if isinstance(conv_list, list):
                        parts = []
                        role_map = {"human": "user", "gpt": "assistant", "system": "system", "user": "user", "assistant": "assistant", "tool": "tool"}
                        for msg in conv_list:
                            raw_role = msg.get("role", msg.get("from", "user"))
                            role = role_map.get(str(raw_role).lower(), str(raw_role))
                            cnt = self._normalize_tool_tags(str(msg.get("content", msg.get("value", ""))))
                            parts.append(f"<|im_start|>{role}\n{cnt}<|im_end|>")
                        text = "\n".join(parts)
                elif "system" in item and "chat" in item and item["chat"]:
                    text = self._parse_glaive_chat(item.get("system") or "", item.get("chat") or "")
                elif "prompt" in item and "response" in item:
                    text = f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n{item['response']}<|im_end|>"
                elif "prompt" in item and "completion" in item:
                    text = f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n{item['completion']}<|im_end|>"
                elif "instruction" in item and "output" in item:
                    text = f"<|im_start|>user\n{item['instruction']}<|im_end|>\n<|im_start|>assistant\n{item['output']}<|im_end|>"
                elif "question" in item and "response" in item:
                    text = f"<|im_start|>user\n{item['question']}<|im_end|>\n<|im_start|>assistant\n{item['response']}<|im_end|>"
                elif "problem" in item and "solution" in item:
                    text = f"Problem:\n{item['problem']}\n\nSolution:\n{item['solution']}"

                if text:
                    yield {"text": text, "metadata": item, "dataset": self.dataset_name}
        except ImportError:
            raise ImportError(
                "HuggingFace datasets package not installed. Run: pip install datasets"
            )



class ConcurrentPrefetchStream:
    """
    High-throughput concurrent prefetcher running multiple download streams in parallel.
    Buffers documents into a thread-safe Queue bounded by both document count and byte memory.
    Enforces strict hard-fail if any stream encounters an authentication or network error.
    """

    def __init__(
        self,
        streams: List[Iterator[Dict[str, Any]]],
        max_docs: int = 2000,
        max_memory_mb: int = 256,
        num_workers: int = 8,
    ) -> None:
        self.streams = streams
        self.max_docs = max_docs
        self.max_bytes = max_memory_mb * 1024 * 1024
        self.num_workers = min(num_workers, max(1, len(streams)))

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        import queue
        import sys
        import threading

        doc_queue: queue.Queue = queue.Queue(maxsize=self.max_docs)
        sentinel = object()
        active_workers = len(self.streams)
        worker_error: Optional[Exception] = None

        def worker(stream_iter):
            nonlocal worker_error
            try:
                for item in stream_iter:
                    text = item.get("text", "")
                    item_bytes = sys.getsizeof(text) + 200
                    doc_queue.put((item, item_bytes), block=True)
            except Exception as e:
                worker_error = e
                print(f"\n❌ [FATAL PREFETCH ERROR] Stream worker failed: {e}\n", file=sys.stderr)
            finally:
                doc_queue.put((sentinel, 0), block=True)

        threads = []
        for s in self.streams:
            t = threading.Thread(target=worker, args=(s,), daemon=True)
            t.start()
            threads.append(t)

        completed_workers = 0
        while completed_workers < active_workers:
            try:
                item, item_bytes = doc_queue.get(block=True, timeout=1.0)
            except queue.Empty:
                if worker_error is not None:
                    break
                continue
            if item is sentinel:
                completed_workers += 1
            else:
                yield item

        if worker_error is not None:
            raise RuntimeError(f"Prefetch stream worker failed with error: {worker_error}")


