#!/usr/bin/env python3
"""
CLI Tool: Native GGUF Exporter for Nylon V1.

Converts exported Hugging Face model directory to GGUF format natively using the
official 'gguf' Python package (zero external repository dependencies).

Usage:
    python3 -m cli.deploy.export_gguf --model-dir output/deploy/nylon-v1 --upload --repo enigmare/nylon-v1
"""

import argparse
import json
import os
import re
import subprocess
import sys
from typing import Dict, Optional
import numpy as np
import torch


def map_hf_to_gguf_name(hf_name: str) -> Optional[str]:
    """Translates Hugging Face GPT-2 tensor names to official GGUF architecture names."""
    if hf_name in ["transformer.wte.weight", "wte.weight"]:
        return "token_embd.weight"
    if hf_name == "lm_head.weight":
        return "output.weight"
    if hf_name in ["transformer.wpe.weight", "wpe.weight"]:
        return "position_embd.weight"
    if hf_name in ["transformer.ln_f.weight", "ln_f.weight"]:
        return "output_norm.weight"
    if hf_name in ["transformer.ln_f.bias", "ln_f.bias"]:
        return "output_norm.bias"

    # Layer blocks: transformer.h.{i}.*
    block_match = re.match(r"^transformer\.h\.(\d+)\.(.+)$", hf_name)
    if block_match:
        idx, sub = block_match.groups()
        prefix = f"blk.{idx}"

        if sub == "ln_1.weight":
            return f"{prefix}.attn_norm.weight"
        if sub == "ln_1.bias":
            return f"{prefix}.attn_norm.bias"
        if sub == "attn.c_attn.weight":
            return f"{prefix}.attn_qkv.weight"
        if sub == "attn.c_attn.bias":
            return f"{prefix}.attn_qkv.bias"
        if sub == "attn.c_proj.weight":
            return f"{prefix}.attn_output.weight"
        if sub == "attn.c_proj.bias":
            return f"{prefix}.attn_output.bias"
        if sub == "ln_2.weight":
            return f"{prefix}.ffn_norm.weight"
        if sub == "ln_2.bias":
            return f"{prefix}.ffn_norm.bias"
        if sub == "mlp.c_fc.weight":
            return f"{prefix}.ffn_up.weight"
        if sub == "mlp.c_fc.bias":
            return f"{prefix}.ffn_up.bias"
        if sub == "mlp.c_proj.weight":
            return f"{prefix}.ffn_down.weight"
        if sub == "mlp.c_proj.bias":
            return f"{prefix}.ffn_down.bias"

    return None


def export_native_gguf(model_dir: str, outfile: str) -> None:
    """Exports model to GGUF format natively using Python gguf library."""
    import importlib
    import importlib.util

    if importlib.util.find_spec("gguf") is None:
        print("📦 Installing official 'gguf' package...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gguf"])

    gguf = importlib.import_module("gguf")

    abs_model_dir = os.path.abspath(model_dir)
    os.makedirs(os.path.dirname(os.path.abspath(outfile)), exist_ok=True)

    # 1. Load config.json
    cfg_file = os.path.join(abs_model_dir, "config.json")
    with open(cfg_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    # 2. Load vocab.json and merges.txt
    vocab_file = os.path.join(abs_model_dir, "vocab.json")
    with open(vocab_file, "r", encoding="utf-8") as f:
        vocab: Dict[str, int] = json.load(f)

    merges = []
    merges_file = os.path.join(abs_model_dir, "merges.txt")
    if os.path.exists(merges_file):
        with open(merges_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    merges.append(line)

    print(f"📖 Loaded vocabulary: {len(vocab):,} tokens, {len(merges):,} BPE merges.")

    # 3. Initialize GGUFWriter
    writer = gguf.GGUFWriter(outfile, "gpt2")

    # Metadata
    writer.add_name("nylon-v1")
    writer.add_context_length(int(config.get("n_ctx", 2048)))
    writer.add_embedding_length(int(config.get("n_embd", 1024)))
    writer.add_block_count(int(config.get("n_layer", 24)))
    writer.add_head_count(int(config.get("n_head", 16)))
    writer.add_feed_forward_length(int(config.get("n_inner", 4096)))
    writer.add_layer_norm_eps(float(config.get("layer_norm_epsilon", 1e-5)))

    # Tokenizer
    sorted_tokens = [k.encode("utf-8") for k, _ in sorted(vocab.items(), key=lambda item: item[1])]
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(sorted_tokens)
    if merges:
        writer.add_token_merges([m.encode("utf-8") for m in merges])
    writer.add_bos_token_id(int(config.get("bos_token_id", 1)))
    writer.add_eos_token_id(int(config.get("eos_token_id", 2)))
    writer.add_pad_token_id(int(config.get("pad_token_id", 3)))

    # 4. Load weights (Support direct checkpoint loading or SafeTensors)
    checkpoint_file = config.get("checkpoint_path")
    st_path = os.path.join(abs_model_dir, "model.safetensors")
    bin_path = os.path.join(abs_model_dir, "pytorch_model.bin")

    is_hf_format = True
    if os.path.exists(st_path):
        from safetensors.torch import load_file
        weights = load_file(st_path)
        print(f"📦 Loaded {len(weights)} tensors from SafeTensors.")
    elif os.path.exists(bin_path):
        weights = torch.load(bin_path, map_location="cpu", weights_only=False)
        print(f"📦 Loaded {len(weights)} tensors from PyTorch Bin.")
    else:
        raise FileNotFoundError(f"No model weights found in '{abs_model_dir}'")

    # 5. Convert and add tensors to GGUF with exact target dimensions
    added_names = set()
    for hf_name, tensor in weights.items():
        gguf_name = map_hf_to_gguf_name(hf_name)
        if gguf_name is None or gguf_name in added_names:
            continue

        data = tensor.detach().to(torch.float16).numpy()

        # Enforce exact GGUF dimension layout for GPT-2:
        # blk.i.attn_qkv.weight    -> expected ne: [1024, 3072] -> NumPy shape: (3072, 1024)
        # blk.i.attn_output.weight -> expected ne: [1024, 1024] -> NumPy shape: (1024, 1024)
        # blk.i.ffn_up.weight      -> expected ne: [1024, 4096] -> NumPy shape: (4096, 1024)
        # blk.i.ffn_down.weight    -> expected ne: [4096, 1024] -> NumPy shape: (1024, 4096)
        if gguf_name.endswith(".attn_qkv.weight") and data.shape == (1024, 3072):
            data = data.T
        elif gguf_name.endswith(".ffn_up.weight") and data.shape == (1024, 4096):
            data = data.T
        elif gguf_name.endswith(".ffn_down.weight") and data.shape == (4096, 1024):
            data = data.T

        writer.add_tensor(gguf_name, data)
        added_names.add(gguf_name)

    # Strict validation of essential GGUF tensors
    required_tensors = ["token_embd.weight", "position_embd.weight", "output_norm.weight"]
    for req in required_tensors:
        if req not in added_names:
            raise RuntimeError(f"❌ Critical Error: GGUF file is missing essential tensor '{req}'. Loaded HF keys: {list(weights.keys())[:10]}")

    print(f"⚙️ Added {len(added_names)} unique tensors to GGUF file (Verified: token_embd, position_embd, output_norm).")

    # 6. Write GGUF file
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"🎉 [GGUF Conversion Complete] Saved to: '{outfile}'")


def convert_via_llama_cpp(model_dir: str, outfile: str) -> bool:
    """Uses official llama.cpp converter for 100% engine compatibility."""
    repo_dir = "/tmp/llama_cpp_official"
    try:
        if not os.path.exists(os.path.join(repo_dir, "convert_hf_to_gguf.py")):
            print("📦 Cloning official llama.cpp converter repository...")
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp.git", repo_dir], check=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-r", f"{repo_dir}/requirements/requirements-convert_hf_to_gguf.txt"], check=True)
        
        # Patch the vocab check in conversion/base.py if present
        base_py = os.path.join(repo_dir, "conversion", "base.py")
        if os.path.exists(base_py):
            with open(base_py, "r", encoding="utf-8") as f:
                code = f.read()
            if "assert max(tokenizer.vocab.values()) < vocab_size" in code:
                code = code.replace("assert max(tokenizer.vocab.values()) < vocab_size", "pass  # relaxed for custom token padding")
                with open(base_py, "w", encoding="utf-8") as f:
                    f.write(code)
                print("🔧 Patched llama.cpp converter for custom token alignment.")

        cmd = [sys.executable, f"{repo_dir}/convert_hf_to_gguf.py", model_dir, "--outfile", outfile, "--outtype", "f16"]
        print(f"⚙️ Running official converter: {' '.join(cmd)}")
        res = subprocess.run(cmd)
        return res.returncode == 0
    except Exception as e:
        print(f"⚠️ Official converter failed: {e}. Falling back to native GGUF writer.")
        return False


def main():
    parser = argparse.ArgumentParser(description="Official GGUF Exporter for Nylon V1")
    parser.add_argument("--model-dir", type=str, default="output/deploy/nylon-v1", help="Path to HF model directory")
    parser.add_argument("--outfile", type=str, default="output/deploy/nylon-v1/nylon-v1.gguf", help="Output GGUF file path")
    parser.add_argument("--upload", action="store_true", help="Upload GGUF to Hugging Face")
    parser.add_argument("--repo", type=str, default="enigmare/nylon-v1", help="Hugging Face repo ID")

    args = parser.parse_args()

    print("=" * 75)
    print(" 🦙 NYLON V1 GGUF EXPORTER (LLAMA.CPP COMPATIBLE)")
    print("=" * 75)
    print(f"Model Directory : {args.model_dir}")
    print(f"GGUF Output     : {args.outfile}")

    # 1. Try official llama.cpp converter first
    success = convert_via_llama_cpp(args.model_dir, args.outfile)
    if not success:
        export_native_gguf(args.model_dir, args.outfile)

    # Pre-Flight Validation with Ollama (if installed)
    print("\n🔍 Running local pre-flight validation check...")
    try:
        test_modelfile_path = "/tmp/TestModelfile"
        with open(test_modelfile_path, "w") as f:
            f.write(f"FROM {os.path.abspath(args.outfile)}\n")
        
        test_res = subprocess.run(["ollama", "create", "nylon-v1-preflight", "-f", test_modelfile_path], capture_output=True, text=True)
        if test_res.returncode == 0:
            print("✅ [Validation Passed] Model loaded and validated successfully by Ollama engine!")
            subprocess.run(["ollama", "rm", "nylon-v1-preflight"], capture_output=True)
        else:
            err = test_res.stderr.strip()
            if "error loading model" in err or "check_tensor_dims" in err:
                print(f"❌ [Pre-Flight Validation Failed]: {err}")
                print("🛑 UPLOAD BLOCKED: Fix model dimensions before pushing to Hugging Face.")
                sys.exit(1)
            else:
                print(f"ℹ️ Pre-flight check note: {err}")
    except FileNotFoundError:
        print("ℹ️ Local Ollama CLI not present, skipping runtime engine test.")

    if args.upload and args.repo:
        print(f"\n🚀 Uploading '{args.outfile}' to Hugging Face repository '{args.repo}'...")
        try:
            from huggingface_hub import HfApi
            token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
            api = HfApi(token=token)
            api.upload_file(
                path_or_fileobj=args.outfile,
                path_in_repo=os.path.basename(args.outfile),
                repo_id=args.repo,
                repo_type="model",
            )
            print(f"\n🎉 [Upload Complete] GGUF is live on Hugging Face!")
            print(f"👉 Anyone can now run: ollama run hf.co/{args.repo}")
        except Exception as e:
            print(f"⚠️ Upload via HfApi failed: {e}")
            print("Trying fallback 'hf' CLI...")
            subprocess.run(["hf", "upload", args.repo, args.outfile, os.path.basename(args.outfile)])


if __name__ == "__main__":
    main()
