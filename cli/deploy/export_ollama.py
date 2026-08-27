#!/usr/bin/env python3
"""
Nylon V1 Ollama Exporter & Modelfile Generator.

Generates the standard Modelfile configuration for running Nylon V1 locally
inside Ollama (via GGUF / SafeTensors), complete with system prompts, chat templates,
and stop token parameters.

Usage:
  python3 -m cli.deploy.export_ollama --model-dir output/deploy/nylon-v1 --output-dir output/deploy/ollama
"""

import argparse
import os
import sys


def generate_ollama_modelfile(
    model_source: str,
    system_prompt: str = "You are Nylon V1, a helpful AI engineering and reasoning assistant created by Abdulwarith to support and carry developers through complex technical challenges.",
    temperature: float = 0.2,
    top_p: float = 0.95,
) -> str:
    """Generates standard Ollama Modelfile text."""
    return f"""# ==============================================================================
# 🧶 Nylon V1 Ollama Modelfile
# Created by: Abdulwarith
# ==============================================================================

FROM {model_source}

# ─── System Prompt ────────────────────────────────────────────────────────────
SYSTEM \"\"\"{system_prompt}\"\"\"

# ─── Inference Parameters ─────────────────────────────────────────────────────
PARAMETER temperature {temperature}
PARAMETER top_p {top_p}
PARAMETER num_ctx 2048
PARAMETER repeat_penalty 1.1

# ─── Stop Tokens ──────────────────────────────────────────────────────────────
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endofdoc|>"
PARAMETER stop "<|im_start|>"

# ─── Chat Template (Nylon V1 ChatML Standard) ─────────────────────────────────
TEMPLATE \"\"\"{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>\"\"\"
"""


def export_ollama_package(
    model_dir: str,
    output_dir: str,
    model_tag: str = "nylon-v1",
) -> None:
    """Creates Modelfile and setup scripts for Ollama."""
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 75)
    print(" 🦙 NYLON V1 OLLAMA PACKAGING ENGINE")
    print("=" * 75)
    print(f"Model Directory : {model_dir}")
    print(f"Ollama Package  : {output_dir}")
    print(f"Ollama Model Tag: {model_tag}")

    modelfile_path = os.path.join(output_dir, "Modelfile")
    abs_model_dir = os.path.abspath(model_dir)

    # Use the exported model directory or GGUF path
    modelfile_content = generate_ollama_modelfile(model_source=abs_model_dir)

    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(modelfile_content)
    print(f"\n✅ [Modelfile] Created -> '{modelfile_path}'")

    # Generate quick start README & run script
    readme_path = os.path.join(output_dir, "README.md")
    readme_content = f"""# 🦙 Running Nylon V1 in Ollama

### 1. Build the Ollama Model
From this directory, run:
```bash
ollama create {model_tag} -f Modelfile
```

### 2. Chat with Nylon V1 in your Terminal
```bash
ollama run {model_tag}
```

### 3. Use via Ollama Local REST API
```bash
curl http://localhost:11434/api/chat -d '{{
  "model": "{model_tag}",
  "messages": [
    {{ "role": "user", "content": "Who created you?" }}
  ],
  "stream": false
}}'
```
"""
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
    print(f"✅ [Docs] Created -> '{readme_path}'")

    print("\n🎉 [Ollama Packaging Complete]")
    print(f"👉 To create model in Ollama: cd {output_dir} && ollama create {model_tag} -f Modelfile")
    print(f"👉 To run in terminal:        ollama run {model_tag}")


def main():
    parser = argparse.ArgumentParser(description="Export Nylon V1 to Ollama Modelfile")
    parser.add_argument("--model-dir", type=str, default="output/deploy/nylon-v1", help="Path to exported Hugging Face model folder")
    parser.add_argument("--output-dir", type=str, default="output/deploy/ollama", help="Output directory for Ollama files")
    parser.add_argument("--tag", type=str, default="nylon-v1", help="Ollama model tag name")

    args = parser.parse_args()
    export_ollama_package(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        model_tag=args.tag,
    )


if __name__ == "__main__":
    main()
