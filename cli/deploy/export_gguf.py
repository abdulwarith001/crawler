#!/usr/bin/env python3
"""
CLI Tool: Convert exported Hugging Face model directory to GGUF format and optionally upload to Hugging Face.

Usage:
    python3 -m cli.deploy.export_gguf --model-dir output/deploy/nylon-v1 --upload --repo enigmare/nylon-v1
"""

import argparse
import os
import subprocess
import sys


def convert_and_upload(model_dir: str, outfile: str, upload: bool = False, repo: str = None):
    abs_model_dir = os.path.abspath(model_dir)
    if not os.path.exists(abs_model_dir):
        print(f"❌ Error: Model directory '{abs_model_dir}' does not exist.")
        sys.exit(1)

    print("=" * 75)
    print(" 🦙 NYLON V1 GGUF EXPORTER FOR OLLAMA & LLAMA.CPP")
    print("=" * 75)
    print(f"Model Directory : {abs_model_dir}")
    print(f"GGUF Output     : {outfile}")

    # Ensure dependencies are installed
    import importlib.util
    for pkg in ["gguf", "transformers"]:
        if importlib.util.find_spec(pkg) is None:
            print(f"📦 Installing '{pkg}' package...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

    # Ensure llama.cpp repository is present with all internal conversion modules
    llama_cpp_dir = "/tmp/llama_cpp_repo"
    convert_script = os.path.join(llama_cpp_dir, "convert_hf_to_gguf.py")
    if not os.path.exists(convert_script):
        print("📥 Cloning llama.cpp repository (shallow depth 1)...")
        if os.path.exists(llama_cpp_dir):
            import shutil
            shutil.rmtree(llama_cpp_dir)
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp.git", llama_cpp_dir])
        print("✅ Converter repository ready.")

    # Ensure config.json vocab_size strictly covers base tokens + all added special tokens
    cfg_path = os.path.join(abs_model_dir, "config.json")
    if os.path.exists(cfg_path):
        import json
        from transformers import AutoTokenizer
        try:
            tok = AutoTokenizer.from_pretrained(abs_model_dir)
            tok_vocab_map = tok.get_vocab()
            required_vocab_size = max(len(tok_vocab_map), max(tok_vocab_map.values()) + 1)
        except Exception:
            vocab_path = os.path.join(abs_model_dir, "vocab.json")
            if os.path.exists(vocab_path):
                with open(vocab_path, "r", encoding="utf-8") as f:
                    v_data = json.load(f)
                    required_vocab_size = max(len(v_data), max(v_data.values()) + 1)
            else:
                required_vocab_size = 32768

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg_data = json.load(f)

        target_vocab_size = max(cfg_data.get("vocab_size", 0), required_vocab_size)
        if cfg_data.get("vocab_size") != target_vocab_size:
            cfg_data["vocab_size"] = target_vocab_size
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg_data, f, indent=2)
            print(f"🔧 Auto-aligned config.json vocab_size -> {target_vocab_size}")

    # Run conversion with explicit GPT-2 BPE pre-tokenizer
    print(f"\n⚙️ Converting '{abs_model_dir}' to GGUF format...")
    cmd = [sys.executable, convert_script, abs_model_dir, "--outfile", outfile, "--outtype", "f16", "--bpe-pre", "gpt-2"]
    res = subprocess.run(cmd, cwd=llama_cpp_dir)

    if res.returncode != 0:
        print("⚠️ Retrying with --bpe-pre default...")
        cmd = [sys.executable, convert_script, abs_model_dir, "--outfile", outfile, "--outtype", "f16", "--bpe-pre", "default"]
        res = subprocess.run(cmd, cwd=llama_cpp_dir)

    if res.returncode != 0:
        print("❌ Conversion failed.")
        sys.exit(res.returncode)

    print(f"🎉 [GGUF Conversion Complete] Saved to '{outfile}'")

    if upload and repo:
        print(f"\n🚀 Uploading '{outfile}' to Hugging Face repo '{repo}'...")
        upload_cmd = ["huggingface-cli", "upload", repo, outfile, os.path.basename(outfile)]
        subprocess.run(upload_cmd)
        print(f"🎉 Uploaded! Anyone can now run:")
        print(f"👉 ollama run hf.co/{repo}")


def main():
    parser = argparse.ArgumentParser(description="Convert HF model to GGUF for Ollama")
    parser.add_argument("--model-dir", type=str, default="output/deploy/nylon-v1", help="Path to HF model directory")
    parser.add_argument("--outfile", type=str, default="output/deploy/nylon-v1/nylon-v1.gguf", help="Output GGUF file path")
    parser.add_argument("--upload", action="store_true", help="Upload GGUF to Hugging Face")
    parser.add_argument("--repo", type=str, default="enigmare/nylon-v1", help="Hugging Face repo ID")

    args = parser.parse_args()
    convert_and_upload(
        model_dir=args.model_dir,
        outfile=args.outfile,
        upload=args.upload,
        repo=args.repo,
    )


if __name__ == "__main__":
    main()
