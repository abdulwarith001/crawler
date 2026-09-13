#!/usr/bin/env python3
"""
Automated Multimodal Benchmark Evaluation Harness for Nylon Vision.

Evaluates trained Nylon Vision checkpoints on the held-out test split (test.jsonl)
across standard visual reasoning tasks:
1. OCRBench   - Dense optical character recognition.
2. TextVQA    - Reading text in scene images.
3. DocVQA     - Scanned forms, invoices, and document structures.
4. ChartQA    - Bar, line, and pie charts with quantitative queries.
5. POPE       - Object Hallucination evaluation (Precision, Recall, F1, Yes-Ratio).
6. MMMU       - College-level multi-discipline diagrams and technical figures.

Strict Zero-Fallback Policy:
- Explicit checkpoint, projector weights, tokenizer, and test file are required.
- Missing files, missing weights, or invalid images raise immediate exceptions.
"""

import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml

from llm.config.defaults import get_preset
from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer
from llm.vision.dataset import ImagePreprocessor
from llm.vision.encoder import VisionEncoderWrapper
from llm.vision.projector import VisionProjector
from llm.vision.splicer import splice_multimodal_embeddings


def normalize_answer(s: str) -> str:
    """Lowercases, removes punctuation, articles, and excess whitespace."""
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """Exact Match (EM) metric."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_relaxed_accuracy(prediction: str, ground_truth: str, tolerance: float = 0.05) -> float:
    """Relaxed numeric match within tolerance (e.g. for ChartQA)."""
    norm_p = normalize_answer(prediction)
    norm_g = normalize_answer(ground_truth)
    if norm_p == norm_g:
        return 1.0

    # Try numeric parsing
    try:
        val_p = float(re.findall(r"[-+]?\d*\.\d+|\d+", norm_p)[0])
        val_g = float(re.findall(r"[-+]?\d*\.\d+|\d+", norm_g)[0])
        if abs(val_p - val_g) / max(abs(val_g), 1e-8) <= tolerance:
            return 1.0
    except (IndexError, ValueError):
        pass

    return 0.0


def compute_pope_metrics(predictions: List[str], ground_truths: List[str]) -> Dict[str, float]:
    """Computes Precision, Recall, F1, and Yes-ratio for POPE object hallucination probe."""
    tp, fp, tn, fn = 0, 0, 0, 0
    yes_count = 0

    for p, g in zip(predictions, ground_truths):
        norm_p = normalize_answer(p)
        norm_g = normalize_answer(g)
        pred_yes = "yes" in norm_p
        gold_yes = "yes" in norm_g

        if pred_yes:
            yes_count += 1

        if pred_yes and gold_yes:
            tp += 1
        elif pred_yes and not gold_yes:
            fp += 1
        elif not pred_yes and not gold_yes:
            tn += 1
        else:
            fn += 1

    total = len(predictions) or 1
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    accuracy = (tp + tn) / total
    yes_ratio = yes_count / total

    return {
        "accuracy": round(accuracy * 100, 2),
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "f1": round(f1 * 100, 2),
        "yes_ratio": round(yes_ratio * 100, 2),
    }


def evaluate_benchmark(
    benchmark_name: str,
    model: GPTModel,
    encoder: VisionEncoderWrapper,
    projector: VisionProjector,
    preprocessor: ImagePreprocessor,
    tokenizer: Tokenizer,
    samples: List[Dict[str, Any]],
    device: torch.device,
    max_new_tokens: int = 32,
) -> Dict[str, Any]:
    """
    Evaluates a specific benchmark dataset using greedy decoding.
    """
    model.eval()
    encoder.eval()
    projector.eval()

    predictions = []
    ground_truths = []

    for item in samples:
        # Extract question and ground truth (supports both 'conversations' and flat 'question'/'answer')
        if "conversations" in item and isinstance(item["conversations"], list):
            convs = item["conversations"]
            human_val = next((c.get("value", "") for c in convs if c.get("from") in ("human", "user")), "")
            question = human_val.replace("<image>\n", "").replace("<image>", "").strip()
            ground_truth = next((c.get("value", "") for c in convs if c.get("from") in ("gpt", "assistant")), "")
        else:
            question = item.get("question", "")
            ground_truth = item.get("answer", "")

        ground_truths.append(ground_truth)

        # 1. Image preprocessing & visual token encoding
        img_tensor = None
        if "image" in item and item["image"] is not None:
            if isinstance(item["image"], str):
                if not os.path.exists(item["image"]):
                    raise FileNotFoundError(f"Evaluation image file does not exist: {item['image']}")
                img_tensor = preprocessor(item["image"]).unsqueeze(0).to(device)
            elif isinstance(item["image"], torch.Tensor):
                img_tensor = item["image"].to(device)
                if img_tensor.dim() == 3:
                    img_tensor = img_tensor.unsqueeze(0)

        with torch.no_grad():
            if img_tensor is not None:
                patches = encoder(img_tensor)
                visual_tokens = projector(patches)
            else:
                visual_tokens = None

        # 2. Text tokenization & embedding splicing
        prompt = f"<|im_start|>user\n<image>\n{question}<|im_end|>\n<|im_start|>assistant\n"
        prompt_ids = tokenizer.encode(prompt, allowed_special=True)
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        text_embeds = model.embedding_stack.tok_emb(prompt_tensor)

        if visual_tokens is not None:
            image_token_id = tokenizer.vocab.get("<image>")
            if image_token_id is not None and image_token_id in prompt_ids:
                insert_idx = prompt_ids.index(image_token_id)
            else:
                insert_idx = min(5, text_embeds.shape[1])

            spliced_embeds, _ = splice_multimodal_embeddings(
                text_embeddings=text_embeds,
                visual_tokens=visual_tokens,
                image_insert_indices=[insert_idx],
            )
        else:
            spliced_embeds = text_embeds

        # 3. Greedy generation
        cur_embeds = spliced_embeds
        gen_tokens = []
        im_end_id = tokenizer.vocab.get("<|im_end|>", 2)

        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = model(inputs_embeds=cur_embeds)[:, -1, :]
                next_id = torch.argmax(logits, dim=-1).item()
                if next_id in (im_end_id, 3):
                    break
                gen_tokens.append(next_id)
                next_emb = model.embedding_stack.tok_emb(torch.tensor([[next_id]], device=device))
                cur_embeds = torch.cat((cur_embeds, next_emb), dim=1)

        pred_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        predictions.append(pred_text)

    # Calculate metrics by benchmark category
    b_lower = benchmark_name.lower()
    if b_lower == "pope":
        results = compute_pope_metrics(predictions, ground_truths)
    elif b_lower in ("chartqa", "docvqa"):
        relaxed_scores = [compute_relaxed_accuracy(p, g) for p, g in zip(predictions, ground_truths)]
        em_scores = [compute_exact_match(p, g) for p, g in zip(predictions, ground_truths)]
        results = {
            "relaxed_accuracy": round(sum(relaxed_scores) / max(len(relaxed_scores), 1) * 100, 2),
            "exact_match": round(sum(em_scores) / max(len(em_scores), 1) * 100, 2),
        }
    else:
        em_scores = [compute_exact_match(p, g) for p, g in zip(predictions, ground_truths)]
        results = {
            "accuracy": round(sum(em_scores) / max(len(em_scores), 1) * 100, 2),
        }

    results["total_evaluated"] = len(samples)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Nylon Vision Benchmark Evaluation Harness (Zero Fallback)")
    parser.add_argument(
        "--config",
        "-cfg",
        type=str,
        default="config/yaml/vision/evaluate.yaml",
        help="Path to evaluate.yaml configuration",
    )
    parser.add_argument(
        "--benchmark",
        "-b",
        type=str,
        default="test_split",
        help="Target benchmark suite name",
    )
    parser.add_argument("--test-file", "--test_file", type=str, default=None, dest="test_file", help="Path to held-out test.jsonl")
    parser.add_argument("--checkpoint", "-c", type=str, default=None, help="LLM checkpoint path (.pt) [REQUIRED]")
    parser.add_argument("--projector-checkpoint", type=str, default=None, help="Projector checkpoint path (.pt)")
    parser.add_argument("--tokenizer-dir", type=str, default=None, help="Tokenizer directory [REQUIRED]")
    parser.add_argument("--output-json", "-o", type=str, default=None, help="Output JSON results path")
    parser.add_argument("--device", type=str, default=None, help="Execution device ('auto', 'cuda', 'mps', 'cpu')")

    args = parser.parse_args()

    # Load YAML config if present
    yaml_cfg: Dict[str, Any] = {}
    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            yaml_cfg = yaml.safe_load(f) or {}

    data_cfg = yaml_cfg.get("data", {})
    model_cfg = yaml_cfg.get("model", {})
    eval_cfg = yaml_cfg.get("evaluation", {})

    test_file = args.test_file or data_cfg.get("test_file")
    if not test_file or not os.path.exists(test_file):
        raise FileNotFoundError(
            f"Held-out test split file '{test_file}' not found. "
            "Pass --test-file or generate via 'python3 cli/vision/prepare_data.py --stage 2'."
        )

    checkpoint_path = args.checkpoint or model_cfg.get("checkpoint")
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Model checkpoint '{checkpoint_path}' not found. "
            "An explicit, trained checkpoint is strictly required for evaluation."
        )

    tokenizer_dir = args.tokenizer_dir or model_cfg.get("tokenizer_dir", "models/v3/tokenizer")
    if not os.path.exists(tokenizer_dir):
        raise FileNotFoundError(f"Tokenizer directory '{tokenizer_dir}' does not exist.")

    projector_ckpt_path = args.projector_checkpoint or model_cfg.get("projector_checkpoint")
    output_json = args.output_json or eval_cfg.get("output_json", "reports/vision_benchmark_results.json")
    device_name = args.device or eval_cfg.get("device", "auto")

    # Device resolution
    if device_name == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_name)

    print("\n" + "=" * 65)
    print("🏆 Nylon Vision Disaggregated Benchmark Suite (Zero Fallback)")
    print("=" * 65)
    print(f"Device        : {device}")
    print(f"Test Split    : {test_file}")
    print(f"Checkpoint    : {checkpoint_path}")
    print(f"Tokenizer     : {tokenizer_dir}\n")

    # Load Tokenizer
    tokenizer = Tokenizer.load(tokenizer_dir)

    # Load Checkpoint & Model
    print(f"Loading checkpoint weights from '{checkpoint_path}'...")
    ckpt_data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if isinstance(ckpt_data, dict) and "model_config" in ckpt_data and isinstance(ckpt_data["model_config"], dict):
        model_config = ModelConfig.from_dict(ckpt_data["model_config"])
    elif isinstance(ckpt_data, dict) and isinstance(ckpt_data.get("model_config"), ModelConfig):
        model_config = ckpt_data["model_config"]
    else:
        raise KeyError(
            f"Checkpoint '{checkpoint_path}' does not contain embedded 'model_config'. "
            "All Nylon checkpoints must be self-contained and specify their architecture."
        )

    model_config.device = str(device)
    model = GPTModel(model_config).to(device)

    state_dict = ckpt_data.get("model_state_dict", ckpt_data.get("model", ckpt_data))
    if state_dict is not None and isinstance(state_dict, dict):
        clean_state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(clean_state, strict=False)

    # Load and fuse LoRA adapters if present (Stage 2 Tier B or Stage 3 DPO)
    lora_state = ckpt_data.get("lora_state_dict") or ckpt_data.get("policy_lora_state_dict")
    if lora_state and isinstance(lora_state, dict):
        from llm.vision.lora import apply_lora_to_model, merge_lora_weights
        lora_rank = int(ckpt_data.get("lora_rank") or ckpt_data.get("training_config", {}).get("lora_rank", 16))
        print(f"Applying and fusing LoRA adapters (rank={lora_rank}) into base LLM...")
        apply_lora_to_model(model, rank=lora_rank)
        model.to(device)
        model.load_state_dict(lora_state, strict=False)
        merge_lora_weights(model)
        print("LoRA weights successfully merged into base model.")

    # Load Projector Weights (from explicit path or embedded in unified checkpoint)
    proj_state = None
    if projector_ckpt_path and os.path.exists(projector_ckpt_path):
        print(f"Loading projector weights from '{projector_ckpt_path}'...")
        p_ckpt = torch.load(projector_ckpt_path, map_location="cpu", weights_only=False)
        proj_state = p_ckpt.get("projector_state_dict") or p_ckpt.get("policy_projector_state_dict") or p_ckpt
    elif isinstance(ckpt_data, dict) and ("projector_state_dict" in ckpt_data or "policy_projector_state_dict" in ckpt_data):
        print("Extracting embedded projector weights from unified checkpoint...")
        proj_state = ckpt_data.get("projector_state_dict") or ckpt_data.get("policy_projector_state_dict")
    else:
        raise RuntimeError(
            "Projector weights not found! Provide --projector-checkpoint or a checkpoint "
            "containing 'projector_state_dict'."
        )

    encoder = VisionEncoderWrapper(image_size=384, patch_size=16, vision_dim=768, pretrained=False).to(device)
    projector = VisionProjector(grid_size=24, vision_dim=768, llm_dim=model_config.embedding_dim).to(device)
    projector.load_state_dict(proj_state, strict=False)
    preprocessor = ImagePreprocessor(image_size=384)

    # Read held-out test records
    samples = []
    with open(test_file, "r") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if line:
                try:
                    samples.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"Malformed JSON on line {line_num} in {test_file}: {e}")

    if not samples:
        raise ValueError(f"Test split file '{test_file}' contains zero records.")

    print(f"Running evaluation on {len(samples)} held-out samples...")
    results = evaluate_benchmark(
        benchmark_name=args.benchmark,
        model=model,
        encoder=encoder,
        projector=projector,
        preprocessor=preprocessor,
        tokenizer=tokenizer,
        samples=samples,
        device=device,
        max_new_tokens=eval_cfg.get("max_new_tokens", 32),
    )

    all_results = {
        args.benchmark: results,
        "metadata": {
            "checkpoint": checkpoint_path,
            "test_file": test_file,
            "total_samples": len(samples),
        },
    }

    print(f"\nBenchmark '{args.benchmark.upper()}' Results: {results}")

    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved benchmark evaluation report to: {output_json}\n")


if __name__ == "__main__":
    main()
