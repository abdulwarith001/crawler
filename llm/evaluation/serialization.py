"""
Serialization module for reading/writing evaluation JSON files and managing manifest artifacts safely.
"""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def load_prompts_file(filepath: str) -> Dict[str, Any]:
    """
    Load prompts JSON file and validate structure.
    
    Expected format:
    {
        "version": "1.0",
        "prompts": [
            {"id": "...", "category": "...", "prompt": "..."}
        ]
    }
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Prompts file not found at '{filepath}'.")

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict) or "prompts" not in data:
        raise ValueError(f"Invalid prompts JSON structure in '{filepath}'. Expected top-level 'prompts' array.")

    prompts = data.get("prompts", [])
    if not isinstance(prompts, list):
        raise ValueError(f"Invalid 'prompts' field in '{filepath}'. Must be a list.")

    # Validate unique IDs
    seen_ids = set()
    for idx, p in enumerate(prompts):
        if not isinstance(p, dict):
            raise ValueError(f"Prompt at index {idx} is not an object.")
        pid = p.get("id")
        if not pid or not isinstance(pid, str):
            raise ValueError(f"Prompt at index {idx} missing valid 'id' string.")
        if pid in seen_ids:
            raise ValueError(f"Duplicate prompt ID '{pid}' found in '{filepath}'. Prompt IDs must be unique.")
        seen_ids.add(pid)
        if "prompt" not in p or not isinstance(p["prompt"], str):
            raise ValueError(f"Prompt '{pid}' missing valid 'prompt' string.")

    return data


def save_json_file(filepath: str, data: Any, indent: int = 2) -> None:
    """Save data structure cleanly to a JSON file."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    temp_path = f"{filepath}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    os.replace(temp_path, filepath)


def update_evaluation_manifest(
    output_base_dir: str,
    step: int,
    step_dir_name: str,
    created_at: str,
    prompt_count: int,
    validation_loss: Optional[float] = None,
) -> None:
    """
    Safely update or create evaluations/v1/manifest.json with new evaluation step entry.
    """
    manifest_path = os.path.join(output_base_dir, "manifest.json")
    manifest_data = {"version": "1.0", "evaluations": []}

    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict) and "evaluations" in loaded:
                    manifest_data = loaded
        except Exception:
            pass

    # Filter out existing entry for this step if updating
    evaluations: List[Dict[str, Any]] = [
        e for e in manifest_data.get("evaluations", []) if e.get("step") != step
    ]

    evaluations.append({
        "step": step,
        "path": step_dir_name,
        "created_at": created_at,
        "prompt_count": prompt_count,
        "validation_loss": validation_loss,
    })

    # Sort entries by step integer
    evaluations.sort(key=lambda x: x.get("step", 0))
    manifest_data["evaluations"] = evaluations

    save_json_file(manifest_path, manifest_data)
