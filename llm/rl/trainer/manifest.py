"""
Experiment manifest builder for Stage 4 Verifiable Reasoning RL.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
from typing import Any, Dict, Optional
import torch


class VRRLManifestGenerator:
    """
    Generates structured experiment manifests tracking git commit, configuration, dataset hashes, and hardware.
    """

    @staticmethod
    def get_git_commit() -> str:
        try:
            res = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            return res.stdout.strip()
        except Exception:
            return "unknown_commit"

    @staticmethod
    def get_file_hash(filepath: Optional[str]) -> str:
        if not filepath or not os.path.exists(filepath):
            return "none"
        hasher = hashlib.sha256()
        with open(filepath, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()[:16]

    @classmethod
    def generate(
        cls,
        run_id: str,
        config: Any,
        checkpoint_path: Optional[str] = None,
        dataset_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        config_dict = config if isinstance(config, dict) else vars(config)
        cfg_json = json.dumps(config_dict, sort_keys=True, default=str)
        cfg_hash = hashlib.sha256(cfg_json.encode("utf-8")).hexdigest()[:16]

        gpu_info = []
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                gpu_info.append({
                    "device": i,
                    "name": torch.cuda.get_device_name(i),
                    "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3), 2),
                })

        manifest = {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": cls.get_git_commit(),
            "config_hash": cfg_hash,
            "starting_checkpoint": checkpoint_path,
            "starting_checkpoint_hash": cls.get_file_hash(checkpoint_path),
            "dataset_path": dataset_path,
            "dataset_hash": cls.get_file_hash(dataset_path),
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "gpus": gpu_info,
            "configuration": config_dict,
        }

        return manifest
