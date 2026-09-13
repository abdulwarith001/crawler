#!/usr/bin/env python3
"""
Nylon Vision Data Preparation CLI.

Streams, curates, and formats multimodal datasets directly from the Hugging Face Hub
into standardized manifests for Stage 1 (Alignment) and Stage 2 (Instruction Tuning).

Safety Guards Implemented:
1. Image Sanity & Format Normalization (RGB conversion, min dimension >= 32px, aspect ratio checks).
2. Conversation & Visual Anchor Sanitation (strict alternating turns, non-empty, <image>\n anchor).
3. Cross-Split Zero-Leakage Invariant (strictly asserts train_hashes ∩ val_hashes == ∅).
4. In-Memory MD5 Image Deduplication (prevents redundant image writes across overlapping datasets).
5. Pre-Flight Registry Health Check (--validate-only: dry-runs 1 sample per dataset).
6. Production Audit Transparency Report.
"""

import argparse
import ast
import base64
import hashlib
import io
import json
import os
import random
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple
import urllib.request
import yaml

from PIL import Image


def sanitize_conversations(convs: List[Dict[str, Any]]) -> Optional[List[Dict[str, str]]]:
    """
    Sanitizes conversation turns:
    - Enforces alternating 'human' and 'gpt' roles.
    - Ensures non-empty responses.
    - Handles string values as well as ChatML structured content lists.
    - Enforces that '<image>\n' is present in the first human turn exactly once.
    """
    if not convs or len(convs) < 2:
        return None

    cleaned: List[Dict[str, str]] = []
    for turn in convs:
        role = turn.get("from") or turn.get("role") or ""
        content_raw = turn.get("value") if "value" in turn else turn.get("content")

        if isinstance(content_raw, list):
            # Extract text elements from structured message lists (e.g. ChatML / LLaVA-Mix)
            text_parts = []
            for part in content_raw:
                if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                    text_parts.append(str(part["text"]).strip())
                elif isinstance(part, str):
                    text_parts.append(part.strip())
            val = " ".join(text_parts).strip()
        else:
            val = str(content_raw or "").strip()

        # Code Fence Hygiene: normalize HTML incorrectly labeled as JSON
        if val.startswith("```json\n<html") or val.startswith("```json\n<!DOCTYPE"):
            val = val.replace("```json\n", "```html\n", 1)

        if not val:
            continue

        standard_role = "human" if role in ("human", "user") else "gpt"
        # Prevent back-to-back identical roles
        if cleaned and cleaned[-1]["from"] == standard_role:
            continue

        cleaned.append({"from": standard_role, "value": val})

    if len(cleaned) < 2 or cleaned[0]["from"] != "human" or cleaned[1]["from"] != "gpt":
        return None

    # Visual Anchor Normalization: ensure <image> is in first human turn exactly once
    first_val = cleaned[0]["value"]
    if "<image>" not in first_val:
        cleaned[0]["value"] = f"<image>\n{first_val}"
    else:
        text_without = first_val.replace("<image>", "").strip()
        cleaned[0]["value"] = f"<image>\n{text_without}"

    # Grounding Filter: drop purely speculative ungrounded prompts in favor of factual visual grounding
    first_human_lower = cleaned[0]["value"].lower()
    speculative_prefixes = (
        "what potential activities might",
        "what might the person be thinking",
        "imagine what could",
        "hypothesize what",
        "write a fictional story",
        "speculate on what",
    )
    if any(p in first_human_lower for p in speculative_prefixes):
        return None

    return cleaned


def extract_conversations_from_item(item: Dict[str, Any], default_query: str = "Describe this image in detail.") -> Optional[List[Dict[str, str]]]:
    """
    Extracts and normalizes diverse Hugging Face schemas into standard conversation format:
    [{"from": "human", "value": "<image>\n..."}, {"from": "gpt", "value": "..."}]
    """
    # 1. Pre-existing conversations format (LLaVA / ShareGPT style)
    if "conversations" in item and isinstance(item["conversations"], list) and len(item["conversations"]) >= 2:
        return sanitize_conversations(item["conversations"])

    # 2. OpenAI / ChatML messages format
    if "messages" in item and isinstance(item["messages"], list) and len(item["messages"]) >= 2:
        return sanitize_conversations(item["messages"])

    # 3. Code / Web generation (e.g. WebSight)
    if "html_code" in item and item.get("html_code"):
        raw_convs = [
            {"from": "human", "value": "Generate the HTML and CSS code to recreate this web page design."},
            {"from": "gpt", "value": str(item["html_code"]).strip()},
        ]
        return sanitize_conversations(raw_convs)

    # 4. OCR raw_data / parsed_data (e.g., invoices-and-receipts_ocr_v2)
    if "parsed_data" in item or "raw_data" in item:
        ocr_text = None
        if item.get("raw_data"):
            try:
                raw_obj = json.loads(item["raw_data"]) if isinstance(item["raw_data"], str) else item["raw_data"]
                if isinstance(raw_obj, dict) and "ocr_words" in raw_obj:
                    words = ast.literal_eval(raw_obj["ocr_words"]) if isinstance(raw_obj["ocr_words"], str) else raw_obj["ocr_words"]
                    if isinstance(words, (list, tuple)):
                        ocr_text = " ".join(str(w) for w in words if w)
            except Exception:
                pass
        if not ocr_text and item.get("parsed_data"):
            try:
                p_obj = json.loads(item["parsed_data"]) if isinstance(item["parsed_data"], str) else item["parsed_data"]
                if isinstance(p_obj, dict) and p_obj.get("json"):
                    ocr_text = str(p_obj["json"])
            except Exception:
                pass
        if ocr_text and ocr_text.strip():
            raw_convs = [
                {"from": "human", "value": "Transcribe the text and tabular items from this document."},
                {"from": "gpt", "value": ocr_text.strip()},
            ]
            return sanitize_conversations(raw_convs)

    # 5. Multiple-choice questions (e.g. ScienceQA, AI2D)
    choices = item.get("choices") or item.get("options")
    if isinstance(choices, list) and len(choices) > 1:
        query = (
            item.get("query")
            or item.get("question")
            or item.get("prompt")
            or item.get("instruction")
            or item.get("problem")
            or default_query
        )
        if isinstance(query, dict):
            query = query.get("en") or query.get("text") or query.get("question") or (next(iter(query.values())) if query else default_query)

        hint = item.get("hint")
        formatted_question = str(query).strip()
        if hint and str(hint).strip():
            formatted_question += f"\n\nHint: {str(hint).strip()}"

        option_letters = ["A", "B", "C", "D", "E", "F", "G", "H"]
        choice_lines = []
        for idx, choice in enumerate(choices):
            letter = option_letters[idx] if idx < len(option_letters) else str(idx + 1)
            choice_lines.append(f"{letter}. {str(choice).strip()}")

        formatted_question += "\n\nChoices:\n" + "\n".join(choice_lines)

        # Resolve correct choice text and letter
        raw_ans = item.get("answer")
        ans_idx = None
        if isinstance(raw_ans, int):
            ans_idx = raw_ans
        elif isinstance(raw_ans, str) and raw_ans.strip().isdigit():
            ans_idx = int(raw_ans.strip())
        elif isinstance(raw_ans, str):
            clean_ans = raw_ans.strip().upper()
            if clean_ans in option_letters[:len(choices)]:
                ans_idx = option_letters.index(clean_ans)

        correct_text = None
        correct_letter = None
        if ans_idx is not None and 0 <= ans_idx < len(choices):
            correct_letter = option_letters[ans_idx] if ans_idx < len(option_letters) else str(ans_idx + 1)
            correct_text = str(choices[ans_idx]).strip()
        elif isinstance(raw_ans, str) and raw_ans.strip():
            raw_clean = raw_ans.strip()
            for idx, c in enumerate(choices):
                if str(c).strip().lower() == raw_clean.lower():
                    correct_letter = option_letters[idx] if idx < len(option_letters) else str(idx + 1)
                    correct_text = str(c).strip()
                    break

        if correct_text:
            clean_choice = str(correct_text).strip().rstrip(" .!?;:")
            final_ans_text = f"The correct answer is {correct_letter}. {clean_choice}." if correct_letter else f"The correct answer is {clean_choice}."
            solution = item.get("solution") or item.get("explanation")
            use_thinking = False
            if solution and str(solution).strip():
                clean_solution = str(solution).strip()
                # Balanced thinking distribution: ~40% detailed <think> reasoning for substantive solutions, ~60% direct concise answer
                h = int(hashlib.md5(formatted_question.encode()).hexdigest(), 16)
                if (h % 10 < 4) and len(clean_solution) > 30 and clean_solution.lower() != clean_choice.lower():
                    use_thinking = True

            if use_thinking:
                assistant_value = f"<think>\n{clean_solution}\n</think>\n\n{final_ans_text}"
            else:
                assistant_value = final_ans_text

            raw_convs = [
                {"from": "human", "value": formatted_question},
                {"from": "gpt", "value": assistant_value},
            ]
            return sanitize_conversations(raw_convs)

    # 6. Question / Query extraction
    query = (
        item.get("query")
        or item.get("question")
        or item.get("prompt")
        or item.get("instruction")
        or item.get("problem")
        or default_query
    )

    if isinstance(query, dict):
        query = query.get("en") or query.get("text") or query.get("question") or (next(iter(query.values())) if query else default_query)

    # 6. Answer / Caption / Label extraction
    answer = (
        item.get("response")
        or item.get("answer")
        or item.get("multiple_choice_answer")
        or item.get("ground_truth")
        or item.get("caption")
        or item.get("solution")
        or item.get("text")
        or item.get("label")
        or item.get("sentences_raw")
        or item.get("captions")
    )

    if isinstance(answer, list) and len(answer) > 0:
        answer = answer[0]

    if isinstance(answer, dict):
        answer = answer.get("text") or answer.get("answer") or answer.get("caption") or answer.get("value") or (next(iter(answer.values())) if answer else None)

    if answer is None or not str(answer).strip():
        return None

    clean_ans = str(answer).strip()
    # Normalize simple categorical tokens to Title Case (Yes/No/True/False)
    if clean_ans.lower() in ("yes", "no", "true", "false"):
        clean_ans = clean_ans.capitalize()

    raw_convs = [
        {"from": "human", "value": str(query).strip()},
        {"from": "gpt", "value": clean_ans},
    ]
    return sanitize_conversations(raw_convs)


def extract_and_normalize_image(item: Dict[str, Any]) -> Optional[Tuple[Image.Image, bytes]]:
    """
    Extracts, validates, and normalizes image data from a Hugging Face record.
    Enforces:
    1. Valid image format readable by PIL (including base64 Data URIs).
    2. Strict conversion to 3-channel RGB.
    3. Minimum dimension guard: width, height >= 32px.
    4. Aspect ratio guard: 0.05 <= W/H <= 20.0.
    5. Returns normalized RGB PIL Image and raw bytes for MD5 hashing.
    """
    img_data = item.get("image") or item.get("img") or item.get("png") or item.get("jpg") or item.get("images")
    if img_data is None:
        return None

    if isinstance(img_data, list) and len(img_data) > 0:
        img_data = img_data[0]

    try:
        im: Optional[Image.Image] = None
        if isinstance(img_data, Image.Image):
            im = img_data
        elif isinstance(img_data, (bytes, bytearray)):
            im = Image.open(io.BytesIO(img_data))
        elif isinstance(img_data, dict) and "bytes" in img_data:
            im = Image.open(io.BytesIO(img_data["bytes"]))
        elif isinstance(img_data, dict) and "src" in img_data:
            img_req = urllib.request.Request(img_data["src"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(img_req, timeout=10) as resp:
                im = Image.open(io.BytesIO(resp.read()))
        elif isinstance(img_data, str):
            if os.path.exists(img_data):
                im = Image.open(img_data)
            else:
                # Support Base64 Data URIs (e.g. data:image/png;base64,... or <img src="data:image/...;base64,...">)
                match = re.search(r"data:image/[^;]+;base64,([A-Za-z0-9+/=]+)", img_data)
                if match:
                    raw_b64 = base64.b64decode(match.group(1))
                    im = Image.open(io.BytesIO(raw_b64))

        if im is None:
            return None

        # 1. Strict conversion to RGB
        im = im.convert("RGB")

        # 2. Dimension checks
        w, h = im.size
        if w < 32 or h < 32:
            return None

        # 3. Aspect ratio check
        aspect = w / float(h)
        if aspect < 0.05 or aspect > 20.0:
            return None

        # 4. Normalized JPEG bytes for deterministic MD5 hashing
        bio = io.BytesIO()
        im.save(bio, format="JPEG", quality=95)
        raw_bytes = bio.getvalue()

        return im, raw_bytes

    except Exception:
        return None


def stream_hf_dataset_samples(
    dataset_name: str,
    pillar_or_source: str,
    max_samples: int,
    output_image_dir: str,
    split: str = "train",
    stage: int = 1,
    seen_hashes: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Streams samples directly from a Hugging Face repository with validation and deduplication.
    Returns: (collected_samples, duplicates_dropped)
    """
    from datasets import load_dataset

    print(f"Connecting to Hugging Face repository '{dataset_name}' (split: '{split}', target: {max_samples})...")
    os.makedirs(output_image_dir, exist_ok=True)
    samples: List[Dict[str, Any]] = []
    duplicates_dropped = 0

    try:
        ds = load_dataset(dataset_name, split=split, streaming=True)
    except Exception as e:
        raise RuntimeError(
            f"Failed to stream Hugging Face dataset '{dataset_name}' (split: '{split}'): {e}. "
            f"Please verify repository ID or network connection."
        ) from e

    count = 0
    default_query = "Describe this image in detail." if stage == 1 else "Analyze the provided image and answer the question."

    for item in ds:
        if count >= max_samples:
            break

        img_tuple = extract_and_normalize_image(item)
        if img_tuple is None:
            continue

        im, img_bytes = img_tuple
        img_hash = hashlib.md5(img_bytes).hexdigest()

        # Image Deduplication Guard
        if seen_hashes is not None:
            if img_hash in seen_hashes:
                duplicates_dropped += 1
                continue
            seen_hashes.add(img_hash)

        conversations = extract_conversations_from_item(item, default_query=default_query)
        if not conversations:
            continue

        img_filename = f"{pillar_or_source}_{count:05d}.jpg"
        img_path = os.path.join(output_image_dir, img_filename)
        im.save(img_path, quality=95)

        source_id = str(
            item.get("id")
            or item.get("question_id")
            or item.get("screen_id")
            or item.get("cocoid")
            or item.get("image_id")
            or item.get("file_name")
            or ""
        ).strip()
        if not source_id:
            source_id = f"{split}_{count:05d}"

        record = {
            "id": f"{pillar_or_source}_{count:05d}",
            "image": img_path,
            "img_hash": img_hash,
            "pillar": pillar_or_source,
            "source": dataset_name,
            "source_id": source_id,
            "conversations": conversations,
        }
        samples.append(record)
        count += 1

    print(f"  -> Collected {len(samples)} valid samples (duplicates skipped: {duplicates_dropped}) from '{dataset_name}'.")
    return samples, duplicates_dropped


def run_preflight_validation(
    config_path: str = "config/yaml/vision/vision_data.yaml",
    stage: int = 1,
) -> bool:
    """
    Pre-flight Dry-Run Validator: Tests exactly 1 sample from every dataset in the registry
    to verify schema compliance, image readability, and split accessibility before full ingestion.
    """
    print("\n" + "=" * 65)
    print(f"🩺 Nylon Vision Pre-Flight Registry Health Check (Stage {stage})")
    print("=" * 65)

    if not os.path.exists(config_path):
        print(f"Error: Config file not found at {config_path}")
        return False

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    stage_key = "stage1_alignment" if stage == 1 else "stage2_instruct"
    stage_cfg = cfg.get(stage_key, {})

    target_datasets = []
    if stage == 1:
        for p_name, p_info in stage_cfg.get("pillars", {}).items():
            for ds in p_info.get("datasets", []):
                target_datasets.append((p_name, ds.get("hf_dataset") or ds.get("name"), ds.get("split", "train")))
    else:
        for src in stage_cfg.get("sources", []):
            target_datasets.append((src.get("name"), src.get("hf_dataset") or src.get("name"), src.get("split", "train")))

    all_passed = True
    print(f"Validating {len(target_datasets)} dataset endpoints...\n")

    def _fetch_sample(repo: str, split: str) -> Optional[Dict[str, Any]]:
        # 1. Fast path: Hugging Face Server API /first-rows (~0.5s per dataset)
        try:
            url = f"https://datasets-server.huggingface.co/first-rows?dataset={repo}&config=default&split={split}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode())
                if "rows" in data and len(data["rows"]) > 0:
                    return data["rows"][0]["row"]
        except Exception:
            pass

        # 2. Resilient fallback: Hugging Face streaming
        try:
            from datasets import load_dataset
            ds = load_dataset(repo, split=split, streaming=True)
            return next(iter(ds))
        except Exception:
            pass

        return None

    for partition, repo, split in target_datasets:
        try:
            sample = _fetch_sample(repo, split)
            if sample is None:
                all_passed = False
                print(f"[FAIL] {partition:<18} -> {repo:<35} (Error: Unable to fetch sample)")
                continue

            img_res = extract_and_normalize_image(sample)
            conv_res = extract_conversations_from_item(sample)

            img_status = "✅ OK" if img_res is not None else "❌ NO_IMAGE"
            conv_status = "✅ OK" if conv_res is not None else "❌ NO_TEXT"

            if img_res is None or conv_res is None:
                all_passed = False
                print(f"[FAIL] {partition:<18} -> {repo:<35} (image: {img_status}, text: {conv_status})")
            else:
                w, h = img_res[0].size
                turns = len(conv_res)
                print(f"[PASS] {partition:<18} -> {repo:<35} ({w}x{h}, {turns} turns, split: {split})")
        except Exception as e:
            all_passed = False
            print(f"[FAIL] {partition:<18} -> {repo:<35} (Error: {str(e)[:50]}...)")

    print("\n" + "-" * 65)
    if all_passed:
        print("🎉 All datasets verified healthy! Registry is ready for production streaming.")
    else:
        print("⚠️ One or more datasets failed pre-flight verification.")
    print("=" * 65 + "\n")
    return all_passed


def prepare_data(
    config_path: str = "config/yaml/vision/vision_data.yaml",
    output_dir: Optional[str] = None,
    max_samples: Optional[int] = None,
    stage: int = 1,
) -> Tuple[str, str, int]:
    """
    Main preparation engine reading vision_data.yaml, streaming from Hugging Face Hub,
    enforcing image sanity, deduplicating, ensuring zero cross-split leakage, and writing manifests.
    """
    cfg = {}
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f) or {}

    stage_key = "stage1_alignment" if stage == 1 else "stage2_instruct"
    stage_cfg = cfg.get(stage_key, {})
    total_target = max_samples or stage_cfg.get("total_target_samples", 500)

    # Resolution hierarchy: CLI flag > stage-specific output_dir > global storage output_dir > default
    resolved_output_dir = (
        output_dir
        or stage_cfg.get("output_dir")
        or cfg.get("storage", {}).get("output_dir")
        or ("output/vision" if stage == 1 else "output/vision/instruct")
    )
    images_subdir = (
        stage_cfg.get("images_subdir")
        or cfg.get("storage", {}).get("images_subdir")
        or "images"
    )
    image_dir = os.path.join(resolved_output_dir, images_subdir)
    os.makedirs(image_dir, exist_ok=True)

    # Split Strategy Configuration
    splits_cfg = cfg.get("splits", {})
    strategy = splits_cfg.get("strategy", "dataset_defined_when_available")
    seed = splits_cfg.get("seed", 42)
    train_ratio = float(splits_cfg.get("train_ratio", 0.80))
    val_ratio = float(splits_cfg.get("val_ratio", 0.10))
    test_ratio = float(splits_cfg.get("test_ratio", 0.10))
    total_r = train_ratio + val_ratio + test_ratio
    train_ratio, val_ratio, test_ratio = train_ratio / total_r, val_ratio / total_r, test_ratio / total_r

    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []
    test_records: List[Dict[str, Any]] = []
    unsplit_records: List[Dict[str, Any]] = []

    seen_hashes: Set[str] = set()
    total_duplicates_dropped = 0
    pillar_counts: Dict[str, int] = {}

    print("\n" + "=" * 65)
    print(f"🚀 Nylon Vision Data Preparation: Stage {stage} ({'Alignment' if stage == 1 else 'Instruction Tuning'})")
    print("=" * 65)
    print(f"Target Samples  : {total_target}")
    print(f"Max Seq Length  : {stage_cfg.get('max_seq_length', 2048)}")
    print(f"Split Strategy  : {strategy} (Train: {train_ratio*100:.0f}%, Val: {val_ratio*100:.0f}%, Test: {test_ratio*100:.0f}%)")
    print(f"Output Directory: {resolved_output_dir}")
    print(f"Images Cache    : {image_dir}\n")

    if stage == 1:
        # Stage 1: 5-Pillars with weighted sub-datasets
        pillars_cfg = stage_cfg.get("pillars", {})
        for pillar_name, pinfo in pillars_cfg.items():
            pillar_share = pinfo.get("share", 0.20)
            pillar_quota = max(1, int(total_target * pillar_share))
            print(f"Building Pillar '{pillar_name}' (Quota: {pillar_quota} samples, {pillar_share * 100:.0f}%)...")

            sub_datasets = pinfo.get("datasets", [])
            if not sub_datasets:
                hf_name = pinfo.get("hf_dataset", "nielsr/docvqa_1200_examples")
                sub_datasets = [{"name": pillar_name, "hf_dataset": hf_name, "split": "train", "weight": 1.0}]

            pillar_samples_count = 0
            for ds_info in sub_datasets:
                ds_weight = ds_info.get("weight", 1.0 / len(sub_datasets))
                ds_quota = max(1, int(pillar_quota * ds_weight))
                ds_repo = ds_info.get("hf_dataset") or ds_info.get("name")
                ds_split = ds_info.get("split", "train")
                val_split = ds_info.get("val_split")
                test_split = ds_info.get("test_split")
                val_repo = ds_info.get("val_dataset") or ds_repo
                test_repo = ds_info.get("test_dataset") or ds_repo

                if strategy == "dataset_defined_when_available" and (val_split or ds_info.get("val_dataset")):
                    # Stream official train split
                    train_quota = max(1, int(ds_quota * train_ratio))
                    t_samples, d1 = stream_hf_dataset_samples(
                        dataset_name=ds_repo,
                        pillar_or_source=pillar_name,
                        max_samples=train_quota,
                        output_image_dir=image_dir,
                        split=ds_split,
                        stage=1,
                        seen_hashes=seen_hashes,
                    )
                    train_records.extend(t_samples)
                    pillar_samples_count += len(t_samples)
                    total_duplicates_dropped += d1

                    # Stream validation split
                    val_quota = max(1, int(ds_quota * val_ratio))
                    v_samples, d2 = stream_hf_dataset_samples(
                        dataset_name=val_repo,
                        pillar_or_source=f"{pillar_name}_val",
                        max_samples=val_quota,
                        output_image_dir=image_dir,
                        split=val_split or "validation",
                        stage=1,
                        seen_hashes=seen_hashes,
                    )
                    val_records.extend(v_samples)
                    pillar_samples_count += len(v_samples)
                    total_duplicates_dropped += d2

                    # Stream or partition test split
                    test_quota = max(1, ds_quota - train_quota - val_quota)
                    if test_split:
                        test_samples, d3 = stream_hf_dataset_samples(
                            dataset_name=test_repo,
                            pillar_or_source=f"{pillar_name}_test",
                            max_samples=test_quota,
                            output_image_dir=image_dir,
                            split=test_split,
                            stage=1,
                            seen_hashes=seen_hashes,
                        )
                        test_records.extend(test_samples)
                        pillar_samples_count += len(test_samples)
                        total_duplicates_dropped += d3
                    elif len(v_samples) > 1:
                        # Split half of validation into held-out test
                        half_v = max(1, len(v_samples) // 2)
                        test_records.extend(val_records[-half_v:])
                        val_records = val_records[:-half_v]
                else:
                    # Collect into unsplit pool for deterministic 3-way partition
                    samples, dups = stream_hf_dataset_samples(
                        dataset_name=ds_repo,
                        pillar_or_source=pillar_name,
                        max_samples=ds_quota,
                        output_image_dir=image_dir,
                        split=ds_split,
                        stage=1,
                        seen_hashes=seen_hashes,
                    )
                    unsplit_records.extend(samples)
                    pillar_samples_count += len(samples)
                    total_duplicates_dropped += dups

            pillar_counts[pillar_name] = pillar_samples_count

    else:
        # Stage 2: Instruction Sources with weighted allocation & split protection
        sources_cfg = stage_cfg.get("sources", [])
        num_sources = max(1, len(sources_cfg))
        for src in sources_cfg:
            src_name = src.get("name", "instruct")
            src_weight = src.get("weight", 1.0 / num_sources)
            src_quota = max(1, int(total_target * src_weight))
            src_repo = src.get("hf_dataset") or src.get("name")
            src_split = src.get("split", "train")
            val_split = src.get("val_split")
            test_split = src.get("test_split")
            val_repo = src.get("val_dataset") or src_repo
            test_repo = src.get("test_dataset") or src_repo

            print(f"Building Instruction Source '{src_name}' (Quota: {src_quota} samples)...")

            if strategy == "dataset_defined_when_available" and (val_split or src.get("val_dataset")):
                # Stream official train split
                train_quota = max(1, int(src_quota * train_ratio))
                t_samples, d1 = stream_hf_dataset_samples(
                    dataset_name=src_repo,
                    pillar_or_source=src_name,
                    max_samples=train_quota,
                    output_image_dir=image_dir,
                    split=src_split,
                    stage=2,
                    seen_hashes=seen_hashes,
                )
                train_records.extend(t_samples)
                total_duplicates_dropped += d1

                # Stream validation split
                val_quota = max(1, int(src_quota * val_ratio))
                v_samples, d2 = stream_hf_dataset_samples(
                    dataset_name=val_repo,
                    pillar_or_source=f"{src_name}_val",
                    max_samples=val_quota,
                    output_image_dir=image_dir,
                    split=val_split or "validation",
                    stage=2,
                    seen_hashes=seen_hashes,
                )
                val_records.extend(v_samples)
                total_duplicates_dropped += d2

                # Stream or partition test split
                test_quota = max(1, src_quota - train_quota - val_quota)
                if test_split:
                    test_samples, d3 = stream_hf_dataset_samples(
                        dataset_name=test_repo,
                        pillar_or_source=f"{src_name}_test",
                        max_samples=test_quota,
                        output_image_dir=image_dir,
                        split=test_split,
                        stage=2,
                        seen_hashes=seen_hashes,
                    )
                    test_records.extend(test_samples)
                    total_duplicates_dropped += d3
                elif len(v_samples) > 1:
                    half_v = max(1, len(v_samples) // 2)
                    test_records.extend(val_records[-half_v:])
                    val_records = val_records[:-half_v]

                pillar_counts[src_name] = len(t_samples) + len(v_samples) + (len(test_records) if test_split else 0)
            else:
                samples, dups = stream_hf_dataset_samples(
                    dataset_name=src_repo,
                    pillar_or_source=src_name,
                    max_samples=src_quota,
                    output_image_dir=image_dir,
                    split=src_split,
                    stage=2,
                    seen_hashes=seen_hashes,
                )
                unsplit_records.extend(samples)
                pillar_counts[src_name] = len(samples)
                total_duplicates_dropped += dups

    # Deterministic 3-Way Partition for any Unsplit Datasets
    if unsplit_records:
        random.seed(seed)
        random.shuffle(unsplit_records)
        n = len(unsplit_records)
        if n == 1:
            train_records.extend(unsplit_records)
        elif n == 2:
            train_records.append(unsplit_records[0])
            val_records.append(unsplit_records[1])
        else:
            train_end = max(1, int(n * train_ratio))
            val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))
            if val_end >= n:
                val_end = n - 1
            if train_end >= val_end:
                train_end = max(1, val_end - 1)

            train_records.extend(unsplit_records[:train_end])
            val_records.extend(unsplit_records[train_end:val_end])
            test_records.extend(unsplit_records[val_end:])

        # Guard: ensure test and val get at least 1 sample if n >= 3
        if n >= 3:
            if not test_records and len(train_records) > 1:
                test_records.append(train_records.pop())
            if not val_records and len(train_records) > 1:
                val_records.append(train_records.pop())

    # Invariant Guard 3: Cross-Split Zero-Leakage Assertion across Train, Val, and Test
    train_hashes = {r["img_hash"] for r in train_records if "img_hash" in r}
    clean_val_records = []
    cross_split_leakage_prevented = 0
    for r in val_records:
        if r.get("img_hash") in train_hashes:
            cross_split_leakage_prevented += 1
            continue
        clean_val_records.append(r)
    val_records = clean_val_records

    val_and_train_hashes = train_hashes.union({r["img_hash"] for r in val_records if "img_hash" in r})
    clean_test_records = []
    for r in test_records:
        if r.get("img_hash") in val_and_train_hashes:
            cross_split_leakage_prevented += 1
            continue
        clean_test_records.append(r)
    test_records = clean_test_records

    all_records = train_records + val_records + test_records
    if not all_records:
        raise RuntimeError(f"No valid records were collected for Stage {stage}.")

    train_path = os.path.join(resolved_output_dir, "train.jsonl")
    val_path = os.path.join(resolved_output_dir, "val.jsonl")
    test_path = os.path.join(resolved_output_dir, "test.jsonl")

    # Clean internal img_hash before writing to disk
    with open(train_path, "w") as f:
        for r in train_records:
            clean_r = {k: v for k, v in r.items() if k != "img_hash"}
            f.write(json.dumps(clean_r) + "\n")

    with open(val_path, "w") as f:
        for r in val_records:
            clean_r = {k: v for k, v in r.items() if k != "img_hash"}
            f.write(json.dumps(clean_r) + "\n")

    with open(test_path, "w") as f:
        for r in test_records:
            clean_r = {k: v for k, v in r.items() if k != "img_hash"}
            f.write(json.dumps(clean_r) + "\n")

    # Production Audit Transparency Report
    print("\n" + "=" * 65)
    print("📊 Nylon Vision Dataset Audit Report")
    print("=" * 65)
    print(f"Stage                : Stage {stage} ({'Alignment' if stage == 1 else 'Instruction Tuning'})")
    print(f"Total Samples Saved  : {len(all_records):,}")
    print(f"Split Strategy       : {strategy}")
    print("\nPartition Breakdown:")
    for name, cnt in pillar_counts.items():
        pct = (cnt / len(all_records)) * 100 if all_records else 0
        print(f"  - {name:<18}: {cnt:>6,} samples ({pct:>5.1f}%)")

    print("\nDeduplication & Leakage Guards:")
    print(f"  - Unique Images Saved: {len(seen_hashes):,}")
    print(f"  - Duplicates Dropped : {total_duplicates_dropped:,}")
    print(f"  - Cross-Split Leaks  : {cross_split_leakage_prevented:,} (prevented)")

    print("\nFinal Output Manifests:")
    print(f"  - Train Records      : {len(train_records):,} records -> {train_path}")
    print(f"  - Val Records        : {len(val_records):,} records -> {val_path}")
    print(f"  - Test Records       : {len(test_records):,} records -> {test_path}")
    print("=" * 65 + "\n")

    return train_path, val_path, test_path, len(all_records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare multimodal datasets for Nylon Vision training via Hugging Face Hub",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="config/yaml/vision/vision_data.yaml",
        help="Path to vision_data.yaml specification",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "-o",
        type=str,
        default=None,
        dest="output_dir",
        help="Output directory for manifests and images (defaults to YAML specification)",
    )
    parser.add_argument(
        "--max-samples",
        "--max_samples",
        "-n",
        type=int,
        default=200,
        dest="max_samples",
        help="Number of samples to stream from Hugging Face",
    )
    parser.add_argument(
        "--stage",
        type=int,
        required=True,
        choices=[1, 2],
        help="Training stage target (1: Alignment/Representation, 2: Instruct) [REQUIRED]",
    )
    parser.add_argument(
        "--validate-only",
        "--validate_only",
        action="store_true",
        default=False,
        dest="validate_only",
        help="Run pre-flight health check on all declared dataset endpoints and exit",
    )

    args = parser.parse_args()

    if args.validate_only:
        success = run_preflight_validation(config_path=args.config, stage=args.stage)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if success else 1)

    prepare_data(
        config_path=args.config,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        stage=args.stage,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
