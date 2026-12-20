#!/usr/bin/env python3
"""
Zero-Download Remote Hugging Face Shard Inspector for Nylon Stage 1 & Stage 2 Corpora.

Uses the Hugging Face Hub Tree API and HTTP Range requests (512 bytes per sample) to audit
multi-hundred-GB binary token shards without downloading full files to local disk.

Usage:
    PYTHONPATH=. .venv/bin/python cli/data/inspect_hf_shards.py
    PYTHONPATH=. .venv/bin/python cli/data/inspect_hf_shards.py --repo enigmare/v3-crawler --stages stage1 stage2 --samples-per-domain 2
"""

import argparse
import json
import os
import random
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def get_hf_token() -> Optional[str]:
    """Read Hugging Face token from environment or standard local cache if present."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()
    token_path = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(token_path):
        try:
            with open(token_path, "r", encoding="utf-8") as f:
                val = f.read().strip()
                if val:
                    return val
        except OSError:
            pass
    return None


def http_get_bytes(url: str, token: Optional[str] = None, byte_range: Optional[Tuple[int, int]] = None, timeout: int = 30) -> bytes:
    """Perform an HTTP GET request (optionally with an exact inclusive Range header)."""
    headers = {"User-Agent": "nylon-shard-inspector/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{end}"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def list_hf_tree(repo_id: str, subdir: str, revision: str = "main", token: Optional[str] = None) -> List[Dict[str, Any]]:
    """Recursively list ALL files under a dataset repo subdirectory, following HF API pagination."""
    url: Optional[str] = f"https://huggingface.co/api/datasets/{repo_id}/tree/{revision}/{subdir}?recursive=true&expand=false"
    all_entries: List[Dict[str, Any]] = []
    headers = {"User-Agent": "nylon-shard-inspector/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    while url:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            page = json.loads(resp.read().decode("utf-8"))
            all_entries.extend(page)
            link_header = resp.headers.get("Link", "")
            next_url = None
            for part in link_header.split(","):
                if 'rel="next"' in part:
                    start = part.find("<")
                    end = part.find(">")
                    if start != -1 and end != -1:
                        next_url = part[start + 1 : end]
                        break
            url = next_url
    return all_entries


def fetch_hf_json(repo_id: str, file_path: str, revision: str = "main", token: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fetch and parse a small JSON file (like corpus_manifest.json) from HF."""
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{file_path}"
    try:
        raw = http_get_bytes(url, token=token, timeout=30)
        return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def fetch_shard_slice(
    repo_id: str,
    file_path: str,
    file_size: int,
    num_tokens: int = 256,
    dtype: str = "uint16",
    revision: str = "main",
    token: Optional[str] = None,
    rng: Optional[random.Random] = None,
) -> Tuple[int, np.ndarray]:
    """Download ONLY a tiny byte range (num_tokens * bytes_per_token) from a remote .bin shard."""
    bytes_per_token = 2 if dtype == "uint16" else 4
    np_dtype = np.uint16 if dtype == "uint16" else np.uint32

    total_tokens = file_size // bytes_per_token
    actual_count = min(num_tokens, total_tokens)
    if actual_count <= 0:
        return 0, np.array([], dtype=np_dtype)

    max_offset = max(0, total_tokens - actual_count)
    token_offset = rng.randint(0, max_offset) if (rng is not None and max_offset > 0) else 0
    byte_start = token_offset * bytes_per_token
    byte_end = byte_start + (actual_count * bytes_per_token) - 1

    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{file_path}"
    raw = http_get_bytes(url, token=token, byte_range=(byte_start, byte_end), timeout=30)
    # Guard against servers returning more bytes than requested
    expected_bytes = actual_count * bytes_per_token
    raw = raw[:expected_bytes]
    arr = np.frombuffer(raw, dtype=np_dtype)
    return token_offset, arr


def load_local_tokenizer(tokenizer_path: str):
    """Load local fast HuggingFace tokenizer.json for decoding previews."""
    tok_file = os.path.join(tokenizer_path, "tokenizer.json") if os.path.isdir(tokenizer_path) else tokenizer_path
    if not os.path.exists(tok_file):
        return None
    try:
        from tokenizers import Tokenizer as HFTokenizer
        return HFTokenizer.from_file(tok_file)
    except Exception as e:
        print(f"⚠️  Could not load tokenizer at '{tok_file}': {e}")
        return None


def inspect_stage(
    repo_id: str,
    stage: str,
    revision: str,
    token: Optional[str],
    tokenizer,
    samples_per_domain: int,
    num_tokens: int,
    context_length: int,
    seed: int,
) -> None:
    subdir = f"data/shards/{stage}"
    print("\n" + "=" * 90)
    print(f"  📦 HUGGING FACE STAGE AUDIT: {repo_id} / {subdir}")
    print("=" * 90)

    try:
        entries = list_hf_tree(repo_id, subdir, revision=revision, token=token)
    except urllib.error.HTTPError as e:
        print(f"❌ Failed to list '{subdir}': HTTP {e.code} ({e.reason})")
        if e.code in (401, 403, 404):
            print("   Hint: If the repo is private, export HF_TOKEN=<your_token> and re-run.")
        return
    except Exception as e:
        print(f"❌ Failed to list '{subdir}': {e}")
        return

    # 1. Fetch corpus_manifest.json if present
    manifest = fetch_hf_json(repo_id, f"{subdir}/corpus_manifest.json", revision=revision, token=token)
    dtype_name = "uint16"
    vocab_size = 65536

    if manifest:
        tok_meta = manifest.get("tokenizer", {})
        dtype_name = tok_meta.get("dtype", "uint16")
        vocab_size = int(tok_meta.get("vocab_size", 65536))
        summary = manifest.get("summary", {})
        m_total_tokens = manifest.get("total_tokens") or summary.get("total_tokens", 0)
        print("  📄 MANIFEST SUMMARY (corpus_manifest.json):")
        print(f"     • Created At        : {manifest.get('created_at')}")
        print(f"     • Tokenizer / Dtype : {tok_meta.get('path')} | vocab={vocab_size:,} | dtype={dtype_name}")
        print(f"     • Manifest Tokens   : {m_total_tokens:,}")
        if summary:
            print(f"     • Docs Kept / Ingest: {summary.get('total_documents_kept', 0):,} / {summary.get('total_documents_ingested', 0):,}")
            print(f"     • Exact/Near Dups   : {summary.get('exact_duplicates_removed', 0):,} / {summary.get('near_duplicates_removed', 0):,}")
            print(f"     • Contaminated Rem. : {summary.get('contaminated_documents_removed', 0):,}")
    else:
        print(f"  ⚠️  No corpus_manifest.json found at '{subdir}/corpus_manifest.json'")

    bytes_per_token = 2 if dtype_name == "uint16" else 4

    # 2. Aggregate actual binary shards on HF by (domain, split)
    domain_splits: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    tmp_files: List[str] = []
    bad_files: List[Tuple[str, str]] = []
    other_files: List[str] = []

    for item in entries:
        if item.get("type") != "file":
            continue
        path = item["path"]
        size = int(item.get("size", 0))
        rel = path[len(subdir) + 1 :] if path.startswith(subdir + "/") else path

        if rel.endswith(".tmp"):
            tmp_files.append(rel)
            continue
        if not rel.endswith(".bin"):
            other_files.append(f"{rel} ({size:,} B)")
            continue

        parts = rel.split("/")
        if len(parts) >= 3:
            domain, split = parts[0], parts[1]
        elif len(parts) == 2:
            domain, split = parts[0], "root"
        else:
            domain, split = "root", "root"

        if size == 0:
            bad_files.append((rel, "EMPTY (0 bytes)"))
        elif size % bytes_per_token != 0:
            bad_files.append((rel, f"UNALIGNED BYTE SIZE ({size} % {bytes_per_token} != 0)"))
        elif (size // bytes_per_token) < (context_length + 1):
            bad_files.append((rel, f"TOO SMALL ({size // bytes_per_token:,} tokens < {context_length + 1})"))

        domain_splits[(domain, split)].append({"path": path, "rel": rel, "size": size})

    print("\n  📊 ACTUAL SHARDS ON HUGGING FACE (BY DOMAIN & SPLIT):")
    print(f"  {'Domain':<16} | {'Split':<8} | {'Shards':>7} | {'Size (GB)':>10} | {'Exact Tokens':>16} | {'Share':>7}")
    print(f"  {'-'*16}-+-{'-'*8}-+-{'-'*7}-+-{'-'*10}-+-{'-'*16}-+-{'-'*7}")

    total_train_tokens = 0
    total_all_tokens = 0
    total_all_bytes = 0
    total_all_shards = 0

    for (domain, split), files in sorted(domain_splits.items()):
        b_sum = sum(f["size"] for f in files)
        t_sum = b_sum // bytes_per_token
        total_all_bytes += b_sum
        total_all_tokens += t_sum
        total_all_shards += len(files)
        if split in ("train", "root"):
            total_train_tokens += t_sum

    for (domain, split), files in sorted(domain_splits.items()):
        b_sum = sum(f["size"] for f in files)
        t_sum = b_sum // bytes_per_token
        gb = b_sum / (1024 ** 3)
        pct = (100.0 * t_sum / max(1, total_all_tokens))
        print(f"  {domain:<16} | {split:<8} | {len(files):>7,} | {gb:>10.2f} | {t_sum:>16,} | {pct:>6.2f}%")

    print(f"  {'-'*16}-+-{'-'*8}-+-{'-'*7}-+-{'-'*10}-+-{'-'*16}-+-{'-'*7}")
    print(f"  {'TOTAL':<16} | {'ALL':<8} | {total_all_shards:>7,} | {total_all_bytes/(1024**3):>10.2f} | {total_all_tokens:>16,} | 100.00%")
    print(f"  {'TRAIN ONLY':<16} | {'TRAIN':<8} | {'':>7} | {'':>10} | {total_train_tokens:>16,} |")

    if tmp_files:
        print(f"\n  ⚠️  Found {len(tmp_files)} leftover .tmp file(s): {tmp_files[:5]}")
    if bad_files:
        print(f"\n  ❌ Found {len(bad_files)} problematic shard(s):")
        for rel, reason in bad_files[:10]:
            print(f"     • {rel}: {reason}")
    else:
        print("\n  ✅ Shard Integrity: Zero empty, unaligned, or undersized .bin files.")

    # 3. Byte-Range Sampling & Decoding Verification
    rng = random.Random(seed)
    special_ids = {}
    if tokenizer is not None:
        for sp in ("<pad>", "<unk>", "<bos>", "<eos>", "<|im_start|>", "<|im_end|>", "<|tool_call|>", "<think>"):
            tid = tokenizer.token_to_id(sp)
            if tid is not None:
                special_ids[tid] = sp

    print(f"\n  🔍 ZERO-DOWNLOAD BYTE-RANGE SAMPLE AUDIT ({samples_per_domain} random shard(s)/domain, {num_tokens} tokens each):")
    train_domains = sorted({d for (d, s) in domain_splits.keys() if s in ("train", "root")})
    for domain in train_domains:
        candidates = domain_splits.get((domain, "train")) or domain_splits.get((domain, "root")) or []
        if not candidates:
            continue
        chosen = rng.sample(candidates, k=min(samples_per_domain, len(candidates)))
        for f_info in chosen:
            try:
                offset, arr = fetch_shard_slice(
                    repo_id=repo_id,
                    file_path=f_info["path"],
                    file_size=f_info["size"],
                    num_tokens=num_tokens,
                    dtype=dtype_name,
                    revision=revision,
                    token=token,
                    rng=rng,
                )
            except Exception as e:
                print(f"  ❌ [{domain.upper()}] Range fetch failed for {f_info['rel']}: {e}")
                continue

            max_id = int(arr.max()) if len(arr) else -1
            min_id = int(arr.min()) if len(arr) else -1
            oob = int(np.sum(arr >= vocab_size)) if len(arr) else 0
            zero_pct = (100.0 * float(np.sum(arr == 0)) / max(1, len(arr))) if len(arr) else 0.0
            sp_hits = {name: int(np.sum(arr == tid)) for tid, name in special_ids.items() if int(np.sum(arr == tid)) > 0}

            print(f"\n  🏷️  [{stage.upper()} :: {domain.upper()}] {f_info['rel']} @ token {offset:,}")
            print(f"     • Range: [{min_id}, {max_id}] | OOB (>={vocab_size}): {oob} | Zero/Pad%: {zero_pct:.1f}% | Specials: {sp_hits or 'none'}")
            if tokenizer is not None and len(arr) > 0:
                decoded = tokenizer.decode(arr.tolist(), skip_special_tokens=False)
                clean = decoded.replace("Ġ", " ").replace("Ċ", "\n").strip()
                preview = clean[:380].replace("\n", "\\n")
                print(f"     • Preview: {preview}{'...' if len(clean) > 380 else ''}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-download Hugging Face binary shard inspector")
    parser.add_argument("--repo", type=str, default="enigmare/v3-crawler", help="Hugging Face dataset repo ID")
    parser.add_argument("--revision", type=str, default="main", help="Git revision/branch on Hugging Face")
    parser.add_argument("--stages", nargs="+", default=["stage1", "stage2"], help="Stages to inspect under data/shards/")
    parser.add_argument("--tokenizer", type=str, default="models/v3/tokenizer", help="Local tokenizer path for decoding")
    parser.add_argument("--samples-per-domain", type=int, default=1, help="Random shards to sample per domain")
    parser.add_argument("--num-tokens", type=int, default=200, help="Tokens to fetch per random shard via HTTP Range")
    parser.add_argument("--context-length", type=int, default=4096, help="Minimum expected context length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling")
    args = parser.parse_args()

    token = get_hf_token()
    tokenizer = load_local_tokenizer(args.tokenizer)
    print(f"🔑 HF Auth Token: {'Detected' if token else 'None (public access)'}")
    print(f"🔤 Local Tokenizer: {'Loaded (' + args.tokenizer + ')' if tokenizer else 'Not loaded'}")

    for stage in args.stages:
        inspect_stage(
            repo_id=args.repo,
            stage=stage,
            revision=args.revision,
            token=token,
            tokenizer=tokenizer,
            samples_per_domain=args.samples_per_domain,
            num_tokens=args.num_tokens,
            context_length=args.context_length,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
