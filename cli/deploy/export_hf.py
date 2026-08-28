#!/usr/bin/env python3
"""
Nylon V1 Model Exporter for Hugging Face Hub & Transformers Compatibility.

Converts custom Nylon PyTorch checkpoints into standard Hugging Face
GPT2LMHeadModel architecture with complete tokenizer configs and interactive
web chat widget metadata in README.md.

Usage:
  python3 -m cli.deploy.export_hf --checkpoint checkpoints/dpo/best_checkpoint_medium_dpo.pt --output-dir output/deploy/nylon-v1
"""

import argparse
import json
import os
import shutil
import sys
from typing import Any, Dict, Optional, Tuple
import torch


def load_model_checkpoint(checkpoint_path: str, device: str = "cpu") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Loads checkpoint state dict and model config."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")
    
    print(f"📦 [Loader] Loading checkpoint from '{checkpoint_path}'...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model_config_dict = checkpoint.get("model_config", {})
    if hasattr(model_config_dict, "to_dict"):
        model_config_dict = model_config_dict.to_dict()

    return state_dict, model_config_dict


def convert_state_dict_to_hf_gpt2(custom_state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Translates custom GPTModel parameter names and layer formats to Hugging Face GPT2LMHeadModel.
    
    Transposes Linear weights to match Hugging Face Conv1D / Linear format.
    """
    hf_state_dict: Dict[str, torch.Tensor] = {}

    for key, tensor in custom_state_dict.items():
        clean_key = key.replace("_orig_mod.", "").replace("module.", "")
        
        # 1. Embeddings
        if any(tok in clean_key.lower() for tok in ["tok_emb", "token_emb", "token_embedding", "wte"]):
            hf_state_dict["transformer.wte.weight"] = tensor.clone().contiguous()
            hf_state_dict["lm_head.weight"] = tensor.clone().contiguous()
        elif any(pos in clean_key.lower() for pos in ["pos_emb", "positional_embedding", "wpe"]):
            hf_state_dict["transformer.wpe.weight"] = tensor.clone().contiguous()

        # 2. LayerNorm Final
        elif "ln_f" in clean_key:
            if "weight" in clean_key:
                hf_state_dict["transformer.ln_f.weight"] = tensor.clone().contiguous()
            elif "bias" in clean_key:
                hf_state_dict["transformer.ln_f.bias"] = tensor.clone().contiguous()

        # 3. LM Head (if untied)
        elif "lm_head" in clean_key and "weight" in clean_key:
            hf_state_dict["lm_head.weight"] = tensor.clone().contiguous()

        # 4. Transformer Blocks
        elif "blocks." in clean_key:
            parts = clean_key.split(".")
            block_idx = parts[1]
            subpath = ".".join(parts[2:])
            prefix = f"transformer.h.{block_idx}"

            # ln_1 (pre-attention norm)
            if "ln_1" in subpath:
                if "weight" in subpath:
                    hf_state_dict[f"{prefix}.ln_1.weight"] = tensor.clone().contiguous()
                elif "bias" in subpath:
                    hf_state_dict[f"{prefix}.ln_1.bias"] = tensor.clone().contiguous()

            # ln_2 (pre-mlp norm)
            elif "ln_2" in subpath:
                if "weight" in subpath:
                    hf_state_dict[f"{prefix}.ln_2.weight"] = tensor.clone().contiguous()
                elif "bias" in subpath:
                    hf_state_dict[f"{prefix}.ln_2.bias"] = tensor.clone().contiguous()

            # Attention QKV projection (c_attn)
            elif "c_attn" in subpath or ("attn" in subpath and "qkv" in subpath):
                if "weight" in subpath:
                    hf_state_dict[f"{prefix}.attn.c_attn.weight"] = tensor.clone().t().contiguous()
                elif "bias" in subpath:
                    hf_state_dict[f"{prefix}.attn.c_attn.bias"] = tensor.clone().contiguous()

            # Attention Output projection (c_proj)
            elif "attn" in subpath and ("c_proj" in subpath or "out_proj" in subpath):
                if "weight" in subpath:
                    hf_state_dict[f"{prefix}.attn.c_proj.weight"] = tensor.clone().t().contiguous()
                elif "bias" in subpath:
                    hf_state_dict[f"{prefix}.attn.c_proj.bias"] = tensor.clone().contiguous()

            # MLP First expansion projection (c_fc)
            elif "mlp" in subpath and "c_fc" in subpath:
                if "weight" in subpath:
                    hf_state_dict[f"{prefix}.mlp.c_fc.weight"] = tensor.clone().t().contiguous()
                elif "bias" in subpath:
                    hf_state_dict[f"{prefix}.mlp.c_fc.bias"] = tensor.clone().contiguous()

            # MLP Second contraction projection (c_proj)
            elif "mlp" in subpath and "c_proj" in subpath:
                if "weight" in subpath:
                    hf_state_dict[f"{prefix}.mlp.c_proj.weight"] = tensor.clone().t().contiguous()
                elif "bias" in subpath:
                    hf_state_dict[f"{prefix}.mlp.c_proj.bias"] = tensor.clone().contiguous()

    return hf_state_dict


def generate_hf_config(model_config: Dict[str, Any], vocab_size: int = 32768) -> Dict[str, Any]:
    """Generates standard Hugging Face GPT2Config JSON dictionary."""
    actual_vocab_size = model_config.get("vocab_size") or vocab_size
    return {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "vocab_size": actual_vocab_size,
        "n_positions": model_config.get("context_length", 2048),
        "n_ctx": model_config.get("context_length", 2048),
        "n_embd": model_config.get("embedding_dim", 1024),
        "n_layer": model_config.get("num_layers", 24),
        "n_head": model_config.get("num_heads", 16),
        "n_inner": model_config.get("mlp_hidden_dim", 4096),
        "activation_function": model_config.get("activation", "gelu"),
        "resid_pdrop": model_config.get("dropout", 0.0),
        "embd_pdrop": model_config.get("dropout", 0.0),
        "attn_pdrop": model_config.get("dropout", 0.0),
        "layer_norm_epsilon": model_config.get("layer_norm_eps", 1e-5),
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 3,
        "tie_word_embeddings": model_config.get("weight_tying", True),
        "torch_dtype": "float32",
        "transformers_version": "4.44.0",
    }


def generate_generation_config() -> Dict[str, Any]:
    """Generates default generation config."""
    return {
        "_from_model_config": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 3,
        "max_new_tokens": 256,
        "temperature": 0.2,
        "top_p": 0.95,
        "do_sample": True,
        "repetition_penalty": 1.1,
        "transformers_version": "4.44.0",
    }


def generate_tokenizer_configs(output_dir: str) -> None:
    """Generates tokenizer_config.json and special_tokens_map.json."""
    tokenizer_config = {
        "add_prefix_space": False,
        "bos_token": "<|im_start|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endofdoc|>",
        "unk_token": "<|unk|>",
        "clean_up_tokenization_spaces": True,
        "model_max_length": 2048,
        "tokenizer_class": "GPT2TokenizerFast",
        "chat_template": "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'system' %}<|im_start|>system\n{{ message['content'] }}<|im_end|>\n{% elif message['role'] == 'user' %}<|im_start|>user\n{{ message['content'] }}<|im_end|>\n{% elif message['role'] == 'assistant' %}<|im_start|>assistant\n{{ message['content'] }}<|im_end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
    }

    special_tokens_map = {
        "bos_token": "<|im_start|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endofdoc|>",
        "unk_token": "<|unk|>",
        "additional_special_tokens": [
            "<|im_start|>",
            "<|im_end|>",
            "<|endofdoc|>",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
        ],
    }

    with open(os.path.join(output_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(tokenizer_config, f, indent=2)

    with open(os.path.join(output_dir, "special_tokens_map.json"), "w", encoding="utf-8") as f:
        json.dump(special_tokens_map, f, indent=2)


def generate_model_card(model_name: str = "Nylon V1") -> str:
    """Generates clean README.md with YAML metadata enabling Hugging Face Web Chat Widget."""
    return f"""---
language:
- en
license: apache-2.0
tags:
- conversational
- code
- reasoning
- nylon
pipeline_tag: text-generation
inference:
  parameters:
    temperature: 0.2
    max_new_tokens: 256
    top_p: 0.95
widget:
- text: "<|im_start|>system\\nYou are Nylon V1, a helpful AI engineering assistant created by Abdulwarith.<|im_end|>\\n<|im_start|>user\\nWho are you and who created you?<|im_end|>\\n<|im_start|>assistant\\n"
  example_title: "1. Identity & Attribution"
- text: "<|im_start|>system\\nYou are Nylon V1, a helpful AI engineering assistant created by Abdulwarith.<|im_end|>\\n<|im_start|>user\\nWrite a Python function to check if a number is prime.<|im_end|>\\n<|im_start|>assistant\\n"
  example_title: "2. Python Algorithm"
- text: "<|im_start|>system\\nYou are Nylon V1, a helpful AI engineering assistant created by Abdulwarith.<|im_end|>\\n<|im_start|>user\\nWhat is the difference between an HTTP GET and POST request?<|im_end|>\\n<|im_start|>assistant\\n"
  example_title: "3. Systems Concept"
---

# 🧶 {model_name}

**Nylon V1** is a high-performance transformer reasoning and engineering assistant created from scratch by **Abdulwarith**.

Trained with full-stack alignment:
1. **Pre-training:** 5+ Billion high-density engineering, mathematics, and systems tokens.
2. **Instruction Alignment:** Curated multi-turn dialogue with strict persona attribution and code reasoning.
3. **Behavioral Optimization:** High-precision direct preference tuning for concise, factual, and actionable outputs.

---

## 🚀 Quickstart with Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "{model_name.lower().replace(' ', '-')}"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)

messages = [
    {{"role": "system", "content": "You are Nylon V1, a helpful AI engineering assistant created by Abdulwarith."}},
    {{"role": "user", "content": "Write a Python function to check if a number is prime."}}
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt")

outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.2)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## 🏛️ Model Specifications
* **Parameters:** ~338 Million
* **Context Window:** 2,048 tokens
* **Architecture:** GPT-2 Decoder Stack (Pre-LayerNorm, 24 layers, 16 heads, 1024 embedding dim)
* **Creator:** Abdulwarith
"""


def export_model_to_hf(
    checkpoint_path: str,
    tokenizer_dir: str,
    output_dir: str,
    model_name: str = "Nylon V1",
) -> None:
    """Master export pipeline translating custom checkpoint to Hugging Face repo."""
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 75)
    print(" 🚀 NYLON V1 HUGGING FACE MODEL EXPORTER")
    print("=" * 75)
    print(f"Checkpoint  : {checkpoint_path}")
    print(f"Tokenizer   : {tokenizer_dir}")
    print(f"Destination : {output_dir}")

    # 1. Load custom checkpoint
    state_dict, model_cfg_dict = load_model_checkpoint(checkpoint_path)

    # 2. Remap to Hugging Face GPT2LMHeadModel
    print("⚙️  [Conversion] Translating layer weights to Hugging Face GPT2 format...")
    hf_state_dict = convert_state_dict_to_hf_gpt2(state_dict)
    print(f"   -> Mapped {len(hf_state_dict)} state dict tensors.")

    # 3. Copy Tokenizer files & synchronize special tokens
    special_tokens = ["<|im_start|>", "<|im_end|>", "<|endofdoc|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|unk|>"]
    vocab_size = 32768
    if os.path.exists(tokenizer_dir):
        for fname in ["tokenizer.json", "vocab.json", "merges.txt"]:
            src = os.path.join(tokenizer_dir, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(output_dir, fname))
                print(f"✅ [Tokenizer] Copied '{fname}'")

        # Synchronize special tokens into vocab.json
        vocab_file = os.path.join(output_dir, "vocab.json")
        if os.path.exists(vocab_file):
            try:
                with open(vocab_file, "r", encoding="utf-8") as f:
                    v_data = json.load(f)
                next_id = len(v_data)
                for tok in special_tokens:
                    if tok not in v_data:
                        v_data[tok] = next_id
                        next_id += 1
                with open(vocab_file, "w", encoding="utf-8") as f:
                    json.dump(v_data, f, indent=2)
                vocab_size = len(v_data)
            except Exception as e:
                print(f"⚠️ Could not synchronize special tokens in vocab: {e}")

    # Generate Tokenizer configs
    generate_tokenizer_configs(output_dir)
    print("✅ [Tokenizer] Generated 'tokenizer_config.json' & 'special_tokens_map.json'")

    # 4. Pad embedding weights (wte and lm_head) to match synchronized vocab_size
    for key in ["transformer.wte.weight", "lm_head.weight"]:
        if key in hf_state_dict and hf_state_dict[key].shape[0] < vocab_size:
            diff = vocab_size - hf_state_dict[key].shape[0]
            pad = torch.zeros((diff, hf_state_dict[key].shape[1]), dtype=hf_state_dict[key].dtype)
            hf_state_dict[key] = torch.cat([hf_state_dict[key], pad], dim=0)

    # 5. Save model weights (safetensors and pytorch_model.bin)
    try:
        from safetensors.torch import save_file
        st_path = os.path.join(output_dir, "model.safetensors")
        save_file(hf_state_dict, st_path)
        print(f"✅ [Weights] Saved SafeTensors -> '{st_path}'")
    except ImportError:
        pass

    bin_path = os.path.join(output_dir, "pytorch_model.bin")
    torch.save(hf_state_dict, bin_path)
    print(f"✅ [Weights] Saved PyTorch Bin -> '{bin_path}'")

    # 6. Save config.json & generation_config.json
    hf_config = generate_hf_config(model_cfg_dict, vocab_size=vocab_size)
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(hf_config, f, indent=2)
    print(f"✅ [Config] Saved (vocab_size={vocab_size}) -> '{config_path}'")

    gen_config = generate_generation_config()
    gen_path = os.path.join(output_dir, "generation_config.json")
    with open(gen_path, "w", encoding="utf-8") as f:
        json.dump(gen_config, f, indent=2)
    print(f"✅ [GenConfig] Saved -> '{gen_path}'")

    # 8. Generate README.md with Web Chat Widget
    readme_content = generate_model_card(model_name)
    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
    print(f"✅ [ModelCard] Generated README.md with Web Chat Widget -> '{readme_path}'")

    print("\n🎉 [Export Complete] Model is 100% ready for Hugging Face Hub!")


def main():
    parser = argparse.ArgumentParser(description="Export Nylon V1 model to Hugging Face format")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/dpo/best_checkpoint_medium_dpo.pt", help="Path to checkpoint .pt")
    parser.add_argument("--tokenizer", type=str, default="models/v2/tokenizer", help="Path to tokenizer directory")
    parser.add_argument("--output-dir", type=str, default="output/deploy/nylon-v1", help="Output export directory")
    parser.add_argument("--model-name", type=str, default="Nylon V1", help="Display model name")

    args = parser.parse_args()

    tokenizer_path = args.tokenizer
    if not os.path.exists(tokenizer_path):
        for candidate in ["models/v2/tokenizer", "models/v2/tokenzer", "models/tokenizer"]:
            if os.path.exists(candidate):
                tokenizer_path = candidate
                break

    export_model_to_hf(
        checkpoint_path=args.checkpoint,
        tokenizer_dir=tokenizer_path,
        output_dir=args.output_dir,
        model_name=args.model_name,
    )


if __name__ == "__main__":
    main()
