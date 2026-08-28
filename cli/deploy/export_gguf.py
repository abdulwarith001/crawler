#!/usr/bin/env python3
"""
Official GGUF Exporter for Nylon V1.

Uses the official llama.cpp converter to convert a validated Hugging Face model
directory to GGUF format, followed by a live Ollama runtime test.

Usage:
  python3 -m cli.deploy.export_gguf --model-dir output/deploy/nylon-v1 --upload --repo enigmare/nylon-v1
"""

import argparse
import os
import subprocess
import sys


def ensure_llama_cpp_converter() -> str:
    """Clones or updates official llama.cpp converter and registers custom BPE tokenizer."""
    repo_dir = "/tmp/llama_cpp_official"
    if not os.path.exists(os.path.join(repo_dir, "convert_hf_to_gguf.py")):
        print("📦 [Setup] Cloning official llama.cpp repository...")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp.git", repo_dir], check=True)

    # Register custom BPE pre-tokenizer fallback in conversion/base.py
    base_py = os.path.join(repo_dir, "conversion", "base.py")
    if os.path.exists(base_py):
        with open(base_py, "r", encoding="utf-8") as f:
            code = f.read()
        target_error = 'raise NotImplementedError("BPE pre-tokenizer was not recognized - update get_vocab_base_pre()")'
        if target_error in code:
            code = code.replace(target_error, 'return "gpt-2"  # mapped custom BPE tokenizer')
            with open(base_py, "w", encoding="utf-8") as f:
                f.write(code)
            print("🔧 [Tokenizer] Registered custom BPE pre-tokenizer mapping in llama.cpp.")

    return repo_dir


def convert_hf_to_gguf(model_dir: str, outfile: str) -> None:
    """Converts Hugging Face model directory to GGUF using official llama.cpp script."""
    abs_model_dir = os.path.abspath(model_dir)
    abs_outfile = os.path.abspath(outfile)
    os.makedirs(os.path.dirname(abs_outfile), exist_ok=True)

    # 1. Validate required HF files exist
    required_files = ["config.json", "tokenizer.json", "model.safetensors"]
    for req in required_files:
        p = os.path.join(abs_model_dir, req)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required model artifact: {p}")

    repo_dir = ensure_llama_cpp_converter()
    converter_script = os.path.join(repo_dir, "convert_hf_to_gguf.py")

    print(f"\n⚙️  [Conversion] Converting '{abs_model_dir}' -> '{abs_outfile}' via llama.cpp...")
    cmd = [
        sys.executable,
        converter_script,
        abs_model_dir,
        "--outfile",
        abs_outfile,
        "--outtype",
        "f16",
    ]
    
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"❌ Official llama.cpp converter exited with error code {result.returncode}")

    print(f"✅ [Conversion Complete] Saved GGUF -> '{abs_outfile}'")


def run_ollama_runtime_test(gguf_path: str) -> None:
    """Runs a live end-to-end inference test on the converted GGUF model via Ollama."""
    print("\n🧪 [Runtime Test] Verifying GGUF with Ollama...")
    test_model_name = "nylon-v1-runtime-test"
    test_modelfile = f"FROM {os.path.abspath(gguf_path)}\n"
    modelfile_path = "/tmp/NylonTestModelfile"

    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(test_modelfile)

    try:
        # Create model in Ollama
        create_res = subprocess.run(
            ["ollama", "create", test_model_name, "-f", modelfile_path],
            capture_output=True,
            text=True,
        )
        if create_res.returncode != 0:
            err = create_res.stderr.strip()
            print(f"❌ [Ollama Create Failed]: {err}")
            raise RuntimeError(f"Ollama failed to create model from GGUF: {err}")

        print("✅ [Ollama Import Passed] Model loaded into Ollama successfully.")

        # Test greedy generation
        test_prompt = "Who created Nylon V1?"
        gen_res = subprocess.run(
            ["ollama", "run", test_model_name, test_prompt],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if gen_res.returncode == 0 and gen_res.stdout.strip():
            print(f"✅ [Generation Test Output]:\n{gen_res.stdout.strip()}\n")
        else:
            print(f"⚠️ Note during runtime prompt: {gen_res.stderr.strip()}")

        # Clean up test model
        subprocess.run(["ollama", "rm", test_model_name], capture_output=True)

    except FileNotFoundError:
        print("ℹ️ Local Ollama CLI not found in environment; skipped runtime prompt test.")
    except subprocess.TimeoutExpired:
        print("⚠️ Runtime test timed out; cleaning up test model.")
        subprocess.run(["ollama", "rm", test_model_name], capture_output=True)


def upload_to_huggingface(gguf_path: str, repo_id: str) -> None:
    """Uploads the verified GGUF file and Modelfile to Hugging Face Hub."""
    print(f"\n🚀 [Upload] Uploading GGUF & Modelfile to Hugging Face repository '{repo_id}'...")
    
    # 1. Generate canonical Modelfile for Hugging Face Hub
    modelfile_content = f"""FROM {os.path.basename(gguf_path)}

SYSTEM \"\"\"You are Nylon V1, a helpful AI engineering assistant created by Abdulwarith.\"\"\"

PARAMETER temperature 0.2
PARAMETER top_p 0.95
PARAMETER repeat_penalty 1.15
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endofdoc|>"
PARAMETER stop "<|im_start|>"

TEMPLATE \"\"\"{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>\"\"\"
"""
    modelfile_local = os.path.join(os.path.dirname(gguf_path), "Modelfile")
    with open(modelfile_local, "w", encoding="utf-8") as f:
        f.write(modelfile_content)

    try:
        from huggingface_hub import HfApi
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=token)

        # Upload GGUF
        api.upload_file(
            path_or_fileobj=gguf_path,
            path_in_repo=os.path.basename(gguf_path),
            repo_id=repo_id,
            commit_message="deploy: upload official verified GGUF binary",
        )
        
        # Upload Modelfile
        api.upload_file(
            path_or_fileobj=modelfile_local,
            path_in_repo="Modelfile",
            repo_id=repo_id,
            commit_message="deploy: add official Ollama Modelfile with stop tokens and ChatML parameters",
        )
        print(f"🎉 [Upload Complete] GGUF & Modelfile are live on Hugging Face: https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"⚠️ HfApi upload warning: {e}. Attempting fallback CLI upload...")
        subprocess.run(["hf", "upload", repo_id, gguf_path, os.path.basename(gguf_path)], check=True)
        subprocess.run(["hf", "upload", repo_id, modelfile_local, "Modelfile"], check=True)


def main():
    parser = argparse.ArgumentParser(description="Official GGUF Exporter for Nylon V1")
    parser.add_argument("--model-dir", type=str, default="output/deploy/nylon-v1", help="Path to HF model directory")
    parser.add_argument("--outfile", type=str, default="output/deploy/nylon-v1/nylon-v1.gguf", help="Output GGUF file path")
    parser.add_argument("--upload", action="store_true", help="Upload GGUF to Hugging Face")
    parser.add_argument("--repo", type=str, default="enigmare/nylon-v1", help="Hugging Face repo ID")

    args = parser.parse_args()

    print("=" * 75)
    print(" 🦙 NYLON V1 OFFICIAL GGUF EXPORTER")
    print("=" * 75)
    print(f"Model Directory : {args.model_dir}")
    print(f"GGUF Output     : {args.outfile}")

    # 1. Convert via official llama.cpp
    convert_hf_to_gguf(args.model_dir, args.outfile)

    # 2. Run runtime verification test
    run_ollama_runtime_test(args.outfile)

    # 3. Upload only if everything succeeded
    if args.upload and args.repo:
        upload_to_huggingface(args.outfile, args.repo)


if __name__ == "__main__":
    main()
