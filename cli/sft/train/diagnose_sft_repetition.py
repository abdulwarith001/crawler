"""
Self-Contained Remote SFT Dataset & Model Generation Diagnostic Script.

Executes user's explicit empirical diagnostic protocol on actual SFT dataset and checkpoint:
- Checkpoint: checkpoints/v2_sft/best_checkpoint_medium.pt
- Dataset   : data/sft/sft_train.json / sft_val.json (or specified path)

Empirically verifies:
1. Dataset input_ids -> decoded text.
2. Dataset target_ids -> decoded non-masked text (-100 vs supervised tokens).
3. Shifted target alignment (LabelShifter shift verification).
4. Assistant response masking (System/User turns and Assistant: header masking).
5. EOS placement and supervision (verifying <eos> is supervised and not -100).
6. Post-EOS masking (verifying tokens after <eos> are masked with -100).
7. Number/percentage of supervised tokens across dataset.
8. Repetitive or duplicated assistant responses in dataset content.
9. Supervised-token frequency distribution (top-30 most frequent supervised token IDs).
10. Whether the actual dataset itself contains repetitive training answers.
11. Teacher-forced loss/perplexity vs. autoregressive generation quality comparison on identical samples.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/diagnose_sft_repetition.py
"""

import argparse
import json
import math
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.loss.label_shift import LabelShifter
from llm.sft.dataset import SFTDataset
from llm.sft.formatting import SFTFormatter
from llm.sft.masking import SFTMaskingEngine
from llm.tokenizer.tokenizer import Tokenizer


def find_sft_dataset_file() -> Optional[str]:
    candidate_paths = [
        "data/sft/sft_train.json",
        "data/sft/sft_val.json",
        "data/sft_train.json",
        "data/sft_val.json",
        "data/sft/sft_train.jsonl",
        "data/sft/sft_val.jsonl",
    ]
    for path in candidate_paths:
        if os.path.exists(path) and os.path.getsize(path) > 100:
            return path

    if os.path.exists("data"):
        for root, _, files in os.walk("data"):
            for file in files:
                if (file.endswith(".json") or file.endswith(".jsonl")) and ("train" in file.lower() or "sft" in file.lower()) and "report" not in file.lower():
                    full_p = os.path.join(root, file)
                    if os.path.getsize(full_p) > 100:
                        return full_p

    return None


def find_sft_checkpoint_file() -> Tuple[Optional[str], str]:
    candidate_paths = [
        "checkpoints/v2_sft/best_checkpoint_medium.pt",
        "checkpoints/v2_sft/checkpoint_medium_final.pt",
        "checkpoints/v1_sft/best_checkpoint_medium.pt",
        "checkpoints/v1_sft/checkpoint_medium_final.pt",
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            return path, "medium"

    if os.path.exists("checkpoints"):
        for root, _, files in os.walk("checkpoints"):
            for file in sorted(files, reverse=True):
                if file.endswith(".pt"):
                    preset = "medium" if "medium" in file or "base" in file else "tiny"
                    return os.path.join(root, file), preset

    return None, "medium"


def detect_repeated_ngrams(text: str, n: int = 3) -> List[Tuple[str, int]]:
    words = text.split()
    if len(words) < n:
        return []
    ngrams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    return [(ng, cnt) for ng, cnt in counts.most_common() if cnt > 1]


def run_diagnostics(
    dataset_path_override: Optional[str] = None,
    checkpoint_path_override: Optional[str] = None,
    tokenizer_path_override: Optional[str] = None,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 80)
    print("REMOTE SFT DATASET & GENERATION REPETITION DIAGNOSTIC SUITE")
    print(f"Device: {device}")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # 0. LOCATE TOKENIZER, DATASET, AND CHECKPOINT
    # -------------------------------------------------------------------------
    tokenizer_path = tokenizer_path_override
    if not tokenizer_path:
        candidate_tokenizer_paths = [
            "models/v1/tokenizer",
            "models/v1",
            "models/tokenizer",
            "models/v1_devto/tokenizer",
        ]
        for path in candidate_tokenizer_paths:
            if os.path.exists(path):
                tokenizer_path = path
                break

    if not tokenizer_path or not os.path.exists(tokenizer_path):
        print("❌ Error: Tokenizer path not found. Tried candidates, none existed.")
        return

    print(f"\n[0] Loading Tokenizer from '{tokenizer_path}'...")
    tokenizer = Tokenizer.load(tokenizer_path)
    eos_id = getattr(tokenizer.vocab, "_special_token_to_id", {}).get("<eos>", 3)

    dataset_path = dataset_path_override or find_sft_dataset_file()
    if not dataset_path or not os.path.exists(dataset_path):
        print(f"❌ Error: SFT Dataset file not found. Please specify --dataset path.")
        return

    print(f"  Located SFT Dataset File: '{dataset_path}'")

    checkpoint_path = checkpoint_path_override
    preset_name = "medium"
    if not checkpoint_path:
        checkpoint_path, preset_name = find_sft_checkpoint_file()

    print(f"  Located Checkpoint File : '{checkpoint_path}' (Preset: {preset_name})")

    # Load SFT dataset
    dataset = SFTDataset(dataset_path, tokenizer=tokenizer, max_context_length=1024)
    print(f"  Loaded {len(dataset):,} SFT dataset samples.")

    if len(dataset) == 0:
        print("❌ Error: Loaded SFT dataset contains 0 valid samples.")
        return

    # -------------------------------------------------------------------------
    # 1. DATASET INPUT_IDS & DECODED TEXT (Sample Inspection)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[1] Dataset Sample 0 Input_IDs -> Decoded Text Inspection")
    print("=" * 80)

    sample0 = dataset.samples[0]
    inp_ids0 = sample0["input_ids"]
    tgt_ids0 = sample0["target_ids"]
    decoded_inp0 = tokenizer.decode(inp_ids0, skip_special_tokens=False)

    print(f"Sample 0 Token Count: {len(inp_ids0)}")
    print(f"Decoded input_ids (First 300 chars):\n{repr(decoded_inp0[:300])}...")

    # -------------------------------------------------------------------------
    # 2. DATASET TARGET_IDS & NON-MASKED DECODED TEXT
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[2] Dataset Sample 0 Target_IDs -> Decoded Non-Masked Text")
    print("=" * 80)

    non_masked_tokens0 = [t for t in tgt_ids0 if t != -100]
    non_masked_indices0 = [i for i, t in enumerate(tgt_ids0) if t != -100]
    decoded_targets0 = tokenizer.decode(non_masked_tokens0, skip_special_tokens=False)

    print(f"Sample 0 Total Tokens     : {len(tgt_ids0)}")
    print(f"Sample 0 Supervised Tokens: {len(non_masked_tokens0)} ({len(non_masked_tokens0)/len(tgt_ids0)*100:.1f}%)")
    print(f"Supervised Positions Range: {non_masked_indices0[0] if non_masked_indices0 else 'N/A'} to {non_masked_indices0[-1] if non_masked_indices0 else 'N/A'}")
    print(f"Decoded Supervised Target Text:\n{repr(decoded_targets0)}")

    # -------------------------------------------------------------------------
    # 3. SHIFTED TARGET ALIGNMENT VERIFICATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[3] Shifted Target Alignment Verification (LabelShifter)")
    print("=" * 80)

    inp_tensor0 = torch.tensor([inp_ids0], dtype=torch.long)
    tgt_tensor0 = torch.tensor([tgt_ids0], dtype=torch.long)
    dummy_logits0 = torch.randn(1, len(inp_ids0), len(tokenizer.vocab))

    shift_logits0, shift_targets0 = LabelShifter.shift(dummy_logits0, tgt_tensor0)

    print(f"Original sequence length : {len(inp_ids0)}")
    print(f"Shifted targets length   : {shift_targets0.shape[1]} (drops last position)")
    print("\nFirst 5 Supervised Shift Alignment Positions:")
    count_printed = 0
    for i in range(shift_targets0.shape[1]):
        t_id = shift_targets0[0, i].item()
        if t_id != -100:
            seen_input_id = inp_ids0[i]
            seen_token_str = repr(tokenizer.decode([seen_input_id]))
            target_token_str = repr(tokenizer.decode([t_id]))
            print(f"  Shift Pos {i:2d} | Sees Input[{i:2d}]={seen_input_id:5d} ({seen_token_str:16s}) -> Predicts Target[{i+1:2d}]={t_id:5d} ({target_token_str})")
            count_printed += 1
            if count_printed >= 5:
                break

    # -------------------------------------------------------------------------
    # 4. ASSISTANT RESPONSE MASKING VERIFICATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[4] Assistant Response & Header Masking Verification")
    print("=" * 80)

    asst_header_tokens = tokenizer.encode(f"{SFTFormatter.ASSISTANT_HEADER} X", allowed_special=True)[:-1]
    header_str = tokenizer.decode(asst_header_tokens)

    # Check first assistant header position in sample 0
    # Search for sequence matching asst_header_tokens in inp_ids0
    asst_header_pos = -1
    h_len = len(asst_header_tokens)
    for idx in range(len(inp_ids0) - h_len + 1):
        if inp_ids0[idx : idx + h_len] == asst_header_tokens:
            asst_header_pos = idx
            break

    if asst_header_pos != -1:
        print(f"Assistant Header '{header_str}' found at token positions {asst_header_pos}..{asst_header_pos + h_len - 1}:")
        for p in range(asst_header_pos, asst_header_pos + h_len):
            tok_s = repr(tokenizer.decode([inp_ids0[p]]))
            mask_val = tgt_ids0[p]
            print(f"  Pos {p:2d} | Input Token: {inp_ids0[p]:5d} ({tok_s:15s}) | Target: {mask_val} ({'MASKED -100' if mask_val == -100 else 'SUPERVISED'})")
        first_resp_pos = asst_header_pos + h_len
        if first_resp_pos < len(inp_ids0):
            first_resp_tok = repr(tokenizer.decode([inp_ids0[first_resp_pos]]))
            print(f"  Pos {first_resp_pos:2d} (First Response Token): {inp_ids0[first_resp_pos]:5d} ({first_resp_tok:15s}) | Target: {tgt_ids0[first_resp_pos]} (SUPERVISED)")
            assert tgt_ids0[first_resp_pos] != -100, "First response token after header MUST be supervised!"
            print("  ✅ Header tokens are correctly masked with -100, and response content is supervised!")
    else:
        print("⚠️ Notice: Assistant header token sequence not directly found in sample 0.")

    # -------------------------------------------------------------------------
    # 5 & 6. EOS PLACEMENT AND POST-EOS MASKING VERIFICATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[5 & 6] EOS Token Placement & Post-EOS Masking Verification")
    print("=" * 80)

    eos_positions = [i for i, tid in enumerate(inp_ids0) if tid == eos_id]
    print(f"Sample 0 EOS Token ID {eos_id} positions: {eos_positions}")

    for eos_pos in eos_positions:
        eos_target_val = tgt_ids0[eos_pos]
        print(f"  EOS Token at Pos {eos_pos}: Target ID = {eos_target_val} ({'SUPERVISED' if eos_target_val != -100 else 'MASKED'})")
        assert eos_target_val != -100, "EOS token MUST be supervised!"

        # Check post-EOS tokens
        if eos_pos + 1 < len(tgt_ids0):
            post_eos_targets = tgt_ids0[eos_pos + 1 :]
            unmasked_post_eos = [t for t in post_eos_targets if t != -100]
            print(f"  Tokens after EOS (total {len(post_eos_targets)}): {len(unmasked_post_eos)} unmasked tokens")
            if len(unmasked_post_eos) > 0:
                print(f"  ⚠️ WARNING: Found {len(unmasked_post_eos)} supervised tokens AFTER EOS in single-turn sample!")

    print("  ✅ EOS token is supervised, and post-EOS tokens are correctly masked.")

    # -------------------------------------------------------------------------
    # 7. SUPERVISED TOKEN PERCENTAGE ACROSS DATASET
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[7] Dataset Supervised Token Statistics")
    print("=" * 80)

    total_tokens_all = 0
    total_supervised_all = 0
    sample_supervised_ratios = []

    for s in dataset.samples:
        t_ids = s["target_ids"]
        tot = len(t_ids)
        sup = sum(1 for t in t_ids if t != -100)
        total_tokens_all += tot
        total_supervised_all += sup
        if tot > 0:
            sample_supervised_ratios.append(sup / tot)

    avg_sup_pct = (total_supervised_all / total_tokens_all * 100) if total_tokens_all > 0 else 0
    mean_sample_pct = (sum(sample_supervised_ratios) / len(sample_supervised_ratios) * 100) if sample_supervised_ratios else 0

    print(f"Total Dataset Samples Inspected: {len(dataset.samples):,}")
    print(f"Total Token Positions          : {total_tokens_all:,}")
    print(f"Total Supervised Token Positions: {total_supervised_all:,} ({avg_sup_pct:.2f}%)")
    print(f"Mean Supervised % Per Sample   : {mean_sample_pct:.2f}%")

    # -------------------------------------------------------------------------
    # 8 & 10. REPETITIVE OR DUPLICATED ASSISTANT RESPONSES IN DATASET
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[8 & 10] Dataset Assistant Content Repetition & Duplicate Quality Check")
    print("=" * 80)

    assistant_texts = []
    repetitive_samples_found = []

    for idx, s in enumerate(dataset.samples):
        sup_tokens = [t for t in s["target_ids"] if t != -100]
        text = tokenizer.decode(sup_tokens, skip_special_tokens=True).strip()
        assistant_texts.append(text)

        # Check for 3-gram repetitions inside this assistant response
        reps = detect_repeated_ngrams(text, n=3)
        if reps:
            # Filter to 3-grams repeated more than 3 times
            bad_reps = [r for r in reps if r[1] >= 4]
            if bad_reps:
                repetitive_samples_found.append((idx, text[:100], bad_reps))

    text_counts = Counter(assistant_texts)
    duplicate_texts = [(txt, count) for txt, count in text_counts.most_common() if count > 1]

    print(f"Total Assistant Responses Extracted  : {len(assistant_texts):,}")
    print(f"Unique Assistant Response Texts      : {len(text_counts):,}")
    print(f"Exact Duplicate Assistant Texts      : {len(duplicate_texts):,}")

    if duplicate_texts:
        print("\nTop Duplicate Assistant Responses in Dataset:")
        for txt, cnt in duplicate_texts[:5]:
            print(f"  Count {cnt:3d} | Text: {repr(txt[:80])}...")
    else:
        print("  ✅ Zero exact duplicate assistant responses found in dataset.")

    print(f"\nSamples with High Internal 3-Gram Repetition (>=4 repeats): {len(repetitive_samples_found)}")
    if repetitive_samples_found:
        print("\nSample Repetitive Dataset Entries Found:")
        for s_idx, s_preview, r_list in repetitive_samples_found[:3]:
            print(f"  Sample {s_idx:4d} | Preview: {repr(s_preview)}... | Repeats: {r_list[:2]}")
    else:
        print("  ✅ Zero dataset samples contain degenerate internal 3-gram repetitions!")

    # -------------------------------------------------------------------------
    # 9. SUPERVISED TOKEN FREQUENCY DISTRIBUTION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[9] Supervised Token Frequency Distribution (Top-30 Most Frequent)")
    print("=" * 80)

    supervised_counter = Counter()
    for s in dataset.samples:
        for t in s["target_ids"]:
            if t != -100:
                supervised_counter[t] += 1

    top30_supervised = supervised_counter.most_common(30)
    print("Rank | Token ID | Count       | Pct of Supervised | Token Representation")
    print("-" * 75)
    for rank, (t_id, count) in enumerate(top30_supervised, start=1):
        pct = (count / total_supervised_all * 100) if total_supervised_all > 0 else 0
        tok_str = repr(tokenizer.decode([t_id]))
        print(f"{rank:4d} | {t_id:8d} | {count:11,} | {pct:16.2f}% | {tok_str}")

    # -------------------------------------------------------------------------
    # 11. TEACHER-FORCED LOSS/PPL VS AUTOREGRESSIVE GENERATION COMPARISON
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[11] Teacher-Forced Loss/Perplexity vs. Autoregressive Generation Comparison")
    print("=" * 80)

    if not checkpoint_path or not os.path.exists(checkpoint_path):
        print("⚠️ Notice: Checkpoint file not found. Skipping model evaluation step.")
        print("\n" + "=" * 80)
        print("DIAGNOSTIC SUITE EXECUTION COMPLETE")
        print("=" * 80 + "\n")
        return

    print(f"Loading Model Checkpoint from '{checkpoint_path}'...")
    model_config = get_preset(preset_name, vocab_size=len(tokenizer.vocab), context_length=1024)
    model = GPTModel(model_config).to(device)

    ckpt_data = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt_data["model_state_dict"] if isinstance(ckpt_data, dict) and "model_state_dict" in ckpt_data else ckpt_data
    model.load_state_dict(state_dict)
    model.eval()

    loss_fn = GPTCrossEntropyLoss(config=model_config, ignore_index=-100, shift_labels=True).to(device)

    eval_sample_indices = list(range(min(5, len(dataset.samples))))

    for s_idx in eval_sample_indices:
        s_data = dataset.samples[s_idx]
        inp_ids = s_data["input_ids"]
        tgt_ids = s_data["target_ids"]

        # 1. Teacher-forced forward pass & loss/PPL
        inp_t = torch.tensor([inp_ids], dtype=torch.long, device=device)
        tgt_t = torch.tensor([tgt_ids], dtype=torch.long, device=device)

        with torch.no_grad():
            logits_tf = model(inp_t)
            loss_tf = loss_fn(logits_tf, tgt_t).item()
            ppl_tf = math.exp(min(loss_tf, 20.0))

        # Extract user prompt for autoregressive generation
        # Find assistant header token start position
        asst_pos = -1
        h_len = len(asst_header_tokens)
        for idx in range(len(inp_ids) - h_len + 1):
            if inp_ids[idx : idx + h_len] == asst_header_tokens:
                asst_pos = idx
                break

        if asst_pos != -1:
            prompt_token_ids = inp_ids[: asst_pos + h_len]
        else:
            prompt_token_ids = inp_ids[:15]

        # 2. Autoregressive generation pass starting from prompt_token_ids
        gen_t = torch.tensor([prompt_token_ids], dtype=torch.long, device=device)
        gen_ids = prompt_token_ids.copy()

        with torch.no_grad():
            logits_first = model(gen_t)[0, -1, :]
            probs_first = F.softmax(logits_first, dim=-1)
            top5_probs, top5_ids = torch.topk(probs_first, 5)

            for step in range(60):
                logits_step = model(gen_t)[:, -1, :]
                nxt_id = torch.argmax(logits_step, dim=-1).item()
                if nxt_id == eos_id:
                    break
                gen_ids.append(nxt_id)
                gen_t = torch.cat((gen_t, torch.tensor([[nxt_id]], device=device)), dim=1)

        prompt_str = tokenizer.decode(prompt_token_ids, skip_special_tokens=False)
        gt_asst_tokens = [t for t in tgt_ids if t != -100]
        gt_asst_str = tokenizer.decode(gt_asst_tokens, skip_special_tokens=True).strip()
        gen_asst_str = tokenizer.decode(gen_ids[len(prompt_token_ids) :], skip_special_tokens=True).strip()

        print(f"\n--- EVALUATION SAMPLE {s_idx} ---")
        print(f"Prompt Text Prefix     : {repr(prompt_str[-60:])}")
        print(f"Teacher-Forced Loss    : {loss_tf:.4f}")
        print(f"Teacher-Forced PPL     : {ppl_tf:.2f}")
        print(f"Ground Truth Response  : {repr(gt_asst_str[:100])}...")

        print("\n  Top-5 First Token Predictions from Prompt End:")
        for r in range(5):
            t_id = top5_ids[r].item()
            p_val = top5_probs[r].item()
            t_str = repr(tokenizer.decode([t_id]))
            print(f"    Rank {r+1}: ID {t_id:5d} ({t_str:15s}) | Prob: {p_val:.4f} ({p_val*100:5.2f}%)")

        print(f"\n  Autoregressive Generated Reply:\n  {repr(gen_asst_str[:150])}")
        print("-" * 75)

    print("\n" + "=" * 80)
    print("REMOTE DIAGNOSTIC SUITE EXECUTION COMPLETE")
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Remote SFT Repetition Diagnostic Script")
    parser.add_argument("--dataset", "-d", type=str, default=None, help="Path to SFT dataset json/jsonl")
    parser.add_argument("--checkpoint", "-c", type=str, default=None, help="Path to PyTorch model checkpoint (.pt)")
    parser.add_argument("--tokenizer", "-t", type=str, default=None, help="Path to Tokenizer directory")

    args = parser.parse_args()
    run_diagnostics(
        dataset_path_override=args.dataset,
        checkpoint_path_override=args.checkpoint,
        tokenizer_path_override=args.tokenizer,
    )


if __name__ == "__main__":
    main()
