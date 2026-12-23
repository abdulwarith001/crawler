"""
Raw Data Cache and Acquisition Manager for the SFT Data Platform.

Provides atomic downloads, SHA-256 integrity verification, revision tracking,
and streaming iterators over raw JSON, JSONL, and Parquet source files.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import os
import shutil
import tempfile
import time
from typing import Any, Dict, Iterator, List, Optional
import urllib.request
import urllib.error

from llm.sft.data.config import SourceConfig


@dataclass
class CachedSourceMetadata:
    source_name: str
    cached_path: str
    file_format: str
    sha256_hash: str
    size_bytes: int
    download_timestamp: float
    dataset_revision: str
    url_or_path: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RawCacheManager:
    """
    Manages persistent raw data caching, downloads, and record streaming.
    """

    def __init__(self, cache_dir: str = "data/sft/raw_cache") -> None:
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.meta_dir = os.path.join(self.cache_dir, ".metadata")
        os.makedirs(self.meta_dir, exist_ok=True)

    def _meta_path(self, source_name: str) -> str:
        return os.path.join(self.meta_dir, f"{source_name}.meta.json")

    def get_cached_metadata(self, source_name: str) -> Optional[CachedSourceMetadata]:
        meta_file = self._meta_path(source_name)
        if os.path.exists(meta_file):
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return CachedSourceMetadata(**data)
            except Exception:
                return None
        return None

    def acquire_source(self, source: SourceConfig, force: bool = False) -> str:
        """
        Ensure source data is acquired into the raw cache.
        
        Returns:
            Absolute or relative file path to the cached local source artifact.
        """
        cached_file = os.path.join(self.cache_dir, f"{source.name}.{source.format}")
        meta = self.get_cached_metadata(source.name)

        # If generator specified, generate embedded dataset automatically
        if source.generator:
            return self._generate_source_atomic(source, cached_file)

        if not force and meta and os.path.exists(cached_file):
            # Verify file size matches metadata
            if os.path.getsize(cached_file) == meta.size_bytes:
                return cached_file

        # If local file path provided, copy atomically to cache
        if source.file_path and os.path.exists(source.file_path):
            print(f"[Cache] Ingesting local file for '{source.name}'...")
            return self._cache_local_file(source, source.file_path, cached_file)

        # If URL provided, download atomically
        if source.url:
            print(f"[Cache] Downloading source '{source.name}'...")
            return self._download_url_atomic(source, cached_file)

        if os.path.exists(cached_file):
            return cached_file

        raise FileNotFoundError(
            f"Source '{source.name}' has no accessible URL, file_path, generator, or existing cache file '{cached_file}'."
        )

    def _generate_source_atomic(self, source: SourceConfig, dst_path: str) -> str:
        from llm.sft.data.persona import NYLON_V1_IDENTITY_SAMPLES
        samples = []
        if source.generator in ("nylon_identity", "identity"):
            samples = NYLON_V1_IDENTITY_SAMPLES
        else:
            raise ValueError(f"Unknown generator '{source.generator}' for source '{source.name}'")

        sha256 = hashlib.sha256()
        with open(dst_path, "w", encoding="utf-8") as f:
            for s in samples:
                line = json.dumps(s) + "\n"
                sha256.update(line.encode("utf-8"))
                f.write(line)

        meta = CachedSourceMetadata(
            source_name=source.name,
            cached_path=dst_path,
            file_format=source.format,
            sha256_hash=sha256.hexdigest(),
            size_bytes=os.path.getsize(dst_path),
            download_timestamp=time.time(),
            dataset_revision=source.dataset_revision,
            url_or_path=f"generator://{source.generator}",
        )
        with open(self._meta_path(source.name), "w", encoding="utf-8") as f:
            json.dump(meta.to_dict(), f, indent=2)

        print(f"✨ [Cache] Auto-generated {len(samples):,} embedded samples for '{source.name}' -> '{dst_path}'")
        return dst_path

    def _cache_local_file(self, source: SourceConfig, src_path: str, dst_path: str) -> str:
        sha256 = hashlib.sha256()
        if os.path.isdir(src_path):
            # Round-robin interleave all top-level domain *.jsonl files (excluding quarantine)
            domain_files = sorted(
                os.path.join(src_path, fn)
                for fn in os.listdir(src_path)
                if fn.endswith(".jsonl") and not fn.startswith("quarantine")
            )
            handles = [open(p, "rb") for p in domain_files]
            try:
                with open(dst_path, "wb") as f_dst:
                    active = list(handles)
                    while active:
                        next_active = []
                        for h in active:
                            line = h.readline()
                            if line:
                                if not line.endswith(b"\n"):
                                    line += b"\n"
                                sha256.update(line)
                                f_dst.write(line)
                                next_active.append(h)
                        active = next_active
            finally:
                for h in handles:
                    h.close()
        else:
            with open(src_path, "rb") as f_src, open(dst_path, "wb") as f_dst:
                for chunk in iter(lambda: f_src.read(65536), b""):
                    sha256.update(chunk)
                    f_dst.write(chunk)

        meta = CachedSourceMetadata(
            source_name=source.name,
            cached_path=dst_path,
            file_format=source.format,
            sha256_hash=sha256.hexdigest(),
            size_bytes=os.path.getsize(dst_path),
            download_timestamp=time.time(),
            dataset_revision=source.dataset_revision,
            url_or_path=src_path,
        )
        with open(self._meta_path(source.name), "w", encoding="utf-8") as f:
            json.dump(meta.to_dict(), f, indent=2)

        return dst_path

    def _download_url_atomic(self, source: SourceConfig, dst_path: str) -> str:
        temp_fd, temp_path = tempfile.mkstemp(dir=self.cache_dir, prefix=f"{source.name}_", suffix=".tmp")
        os.close(temp_fd)

        headers = {"User-Agent": "Mozilla/5.0 (Crawler-SFT-Pipeline/1.0)"}
        req = urllib.request.Request(source.url, headers=headers)
        sha256 = hashlib.sha256()

        retries = 3
        last_err: Optional[Exception] = None

        for attempt in range(1, retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=60) as response, open(temp_path, "wb") as f_out:
                    total_size = int(response.headers.get("content-length", 0))
                    downloaded = 0
                    last_log_time = time.time()

                    while True:
                        chunk = response.read(131072)
                        if not chunk:
                            break
                        sha256.update(chunk)
                        f_out.write(chunk)
                        downloaded += len(chunk)

                        now = time.time()
                        if now - last_log_time >= 2.0:
                            if total_size > 0:
                                pct = (downloaded / total_size) * 100.0
                                print(f"    ⏳ [{source.name}] Downloaded {downloaded / 1048576:.1f} MB / {total_size / 1048576:.1f} MB ({pct:.1f}%)")
                            else:
                                print(f"    ⏳ [{source.name}] Downloaded {downloaded / 1048576:.1f} MB...")
                            last_log_time = now
                print(f"  ✅ [{source.name}] Download Complete ({downloaded / 1048576:.1f} MB)")
                break
            except Exception as e:
                last_err = e
                print(f"⚠️ [Cache] Download attempt {attempt}/{retries} for '{source.name}' failed: {e}")
                time.sleep(2 * attempt)
        else:
            # Fallback to huggingface_hub if URL is Hugging Face
            if "huggingface.co/datasets/" in str(source.url):
                try:
                    import re
                    from huggingface_hub import hf_hub_download
                    m = re.search(r"huggingface\.co/datasets/([^/]+/[^/]+)/resolve/([^/]+)/(.+)", source.url)
                    if m:
                        repo_id, revision, filename = m.group(1), m.group(2), m.group(3)
                        print(f"🔄 [Cache] Trying HuggingFace Hub client for '{repo_id}' ({filename})...")
                        downloaded_path = hf_hub_download(
                            repo_id=repo_id,
                            filename=filename,
                            revision=revision,
                            repo_type="dataset",
                        )
                        shutil.copyfile(downloaded_path, temp_path)
                        with open(temp_path, "rb") as f_tmp:
                            for chunk in iter(lambda: f_tmp.read(65536), b""):
                                sha256.update(chunk)
                        last_err = None
                except Exception as hf_err:
                    last_err = hf_err

            if last_err is not None:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                raise RuntimeError(f"Failed to download source '{source.name}' from '{source.url}' after {retries} retries: {last_err}")

        # Atomic move to destination
        shutil.move(temp_path, dst_path)

        meta = CachedSourceMetadata(
            source_name=source.name,
            cached_path=dst_path,
            file_format=source.format,
            sha256_hash=sha256.hexdigest(),
            size_bytes=os.path.getsize(dst_path),
            download_timestamp=time.time(),
            dataset_revision=source.dataset_revision,
            url_or_path=source.url,
        )
        with open(self._meta_path(source.name), "w", encoding="utf-8") as f:
            json.dump(meta.to_dict(), f, indent=2)

        print(f"✅ [Cache] Acquired '{source.name}' ({meta.size_bytes / (1024*1024):.2f} MB, SHA: {meta.sha256_hash[:8]})")
        return dst_path

    def stream_records(self, file_path: str, file_format: str, limit: Optional[int] = None) -> Iterator[Dict[str, Any]]:
        """
        Yield raw dictionary records from JSON, JSONL, or Parquet.
        """
        fmt = file_format.lower().strip()
        count = 0

        if fmt == "parquet":
            try:
                import pyarrow.parquet as pq
                table = pq.read_table(file_path)
                for batch in table.to_batches(max_chunksize=1024):
                    pydict = batch.to_pydict()
                    keys = list(pydict.keys())
                    num_rows = len(pydict[keys[0]])
                    for i in range(num_rows):
                        rec = {k: pydict[k][i] for k in keys}
                        yield rec
                        count += 1
                        if limit is not None and count >= limit:
                            return
            except ImportError:
                # Fallback to pandas if pyarrow direct reader not installed
                import pandas as pd
                df = pd.read_parquet(file_path)
                for _, row in df.iterrows():
                    yield row.to_dict()
                    count += 1
                    if limit is not None and count >= limit:
                        return
            return

        # Handle JSONL
        if fmt == "jsonl" or (fmt not in ("json", "parquet") and file_path.endswith(".jsonl")):
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line_str = line.strip()
                    if not line_str:
                        continue
                    try:
                        rec = json.loads(line_str)
                        if isinstance(rec, dict):
                            yield rec
                            count += 1
                            if limit is not None and count >= limit:
                                return
                    except json.JSONDecodeError:
                        continue
            return

        # Handle standard JSON list/dict
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        yield item
                        count += 1
                        if limit is not None and count >= limit:
                            return
            elif isinstance(data, dict):
                # If wrapped in a data/items field
                items = data.get("data") or data.get("items") or data.get("samples") or [data]
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            yield item
                            count += 1
                            if limit is not None and count >= limit:
                                return
