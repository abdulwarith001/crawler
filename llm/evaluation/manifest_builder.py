"""
ManifestBuilder: Constructs immutable, cryptographically verifiable eval_manifest.json artifacts.
"""

from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
import platform
import subprocess
import sys
from typing import Any, Dict, List, Optional
import torch

from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer
from .contract import (
    compute_directory_sha256,
    compute_file_sha256,
    EvaluationConfigRecord,
    ExecutionEnvironment,
    ModelMetadata,
    TokenizerMetadata,
)


class ManifestBuilder:
    """
    Builds and writes comprehensive, reproducible evaluation manifests.
    """

    @staticmethod
    def get_git_info() -> Dict[str, Any]:
        """Collect current git commit SHA and working tree status."""
        commit_sha = None
        is_dirty = False
        try:
            res = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                cwd=os.path.dirname(__file__),
            )
            commit_sha = res.stdout.strip()
            status_res = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
                cwd=os.path.dirname(__file__),
            )
            is_dirty = bool(status_res.stdout.strip())
        except Exception:
            pass
        return {"commit_sha": commit_sha, "is_dirty": is_dirty}

    @staticmethod
    def get_execution_environment(seed: int, dtype: str, device: str) -> ExecutionEnvironment:
        """Inspect and record the runtime execution environment."""
        git_info = ManifestBuilder.get_git_info()
        cuda_avail = torch.cuda.is_available()
        gpu_model = torch.cuda.get_device_name(0) if cuda_avail else None
        gpu_count = torch.cuda.device_count() if cuda_avail else 0
        cuda_ver = torch.version.cuda if cuda_avail else None

        return ExecutionEnvironment(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            hostname=platform.node(),
            platform=platform.platform(),
            python_version=sys.version.split()[0],
            torch_version=torch.__version__,
            cuda_available=cuda_avail,
            cuda_version=cuda_ver,
            gpu_model=gpu_model,
            gpu_count=gpu_count,
            device=device,
            dtype=dtype,
            seed=seed,
            git_commit_sha=git_info["commit_sha"],
            git_is_dirty=git_info["is_dirty"],
        )

    @staticmethod
    def get_model_metadata(
        model: GPTModel,
        checkpoint_path: str,
        checkpoint_data: Dict[str, Any],
    ) -> ModelMetadata:
        """Extract exact model architecture parameters and checkpoint integrity hash."""
        cfg = model.model_config
        ckpt_sha = compute_file_sha256(checkpoint_path)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        step = checkpoint_data.get("step", checkpoint_data.get("optimizer_steps", 0))
        epoch = checkpoint_data.get("epoch", 0)
        tokens_consumed = checkpoint_data.get("tokens_consumed", checkpoint_data.get("total_tokens_processed"))

        model_name = checkpoint_data.get("model_version", f"V2_GPT_{cfg.num_layers}L_{cfg.embedding_dim}d")

        return ModelMetadata(
            model_name=model_name,
            model_version=str(checkpoint_data.get("model_version", "v2")),
            total_parameters=total_params,
            trainable_parameters=trainable_params,
            vocab_size=cfg.vocab_size,
            context_length=cfg.context_length,
            embedding_dim=cfg.embedding_dim,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            mlp_hidden_dim=cfg.mlp_hidden_dim or (4 * cfg.embedding_dim),
            activation=cfg.activation,
            tie_embeddings=cfg.tie_embeddings,
            flash_attention=cfg.flash_attention,
            rotary_embeddings=cfg.rotary_embeddings,
            checkpoint_path=os.path.abspath(checkpoint_path),
            checkpoint_sha256=ckpt_sha,
            checkpoint_step=step,
            checkpoint_epoch=epoch,
            training_tokens=tokens_consumed,
        )

    @staticmethod
    def get_tokenizer_metadata(tokenizer_path: str, tokenizer: Tokenizer) -> TokenizerMetadata:
        """Collect tokenizer metadata and directory checksum."""
        tok_sha = compute_directory_sha256(tokenizer_path)
        specials = getattr(tokenizer.config, "special_tokens", [])
        return TokenizerMetadata(
            tokenizer_path=os.path.abspath(tokenizer_path),
            tokenizer_sha256=tok_sha,
            vocab_size=len(tokenizer.vocab),
            special_tokens=specials,
        )

    @staticmethod
    def build_manifest(
        model: GPTModel,
        checkpoint_path: str,
        checkpoint_data: Dict[str, Any],
        tokenizer: Tokenizer,
        tokenizer_path: str,
        eval_config: Dict[str, Any],
        run_dir: str,
        enabled_suites: List[str],
        split: str = "validation",
        limit: Optional[int] = None,
        batch_size: int = 4,
        seed: int = 42,
        dtype: str = "bfloat16",
        device: str = "cuda",
    ) -> Dict[str, Any]:
        """Construct the complete manifest dictionary and save atomically to run_dir."""
        env = ManifestBuilder.get_execution_environment(seed=seed, dtype=dtype, device=device)
        model_meta = ManifestBuilder.get_model_metadata(model, checkpoint_path, checkpoint_data)
        tok_meta = ManifestBuilder.get_tokenizer_metadata(tokenizer_path, tokenizer)

        config_str = json.dumps(eval_config, sort_keys=True)
        import hashlib
        config_sha = hashlib.sha256(config_str.encode("utf-8")).hexdigest()

        config_record = EvaluationConfigRecord(
            config_dict=eval_config,
            config_sha256=config_sha,
            enabled_suites=enabled_suites,
            split=split,
            limit=limit,
            batch_size=batch_size,
        )

        manifest = {
            "schema_version": "2.0.0",
            "eval_framework": "FoundationModelEvalPlatform",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": os.path.basename(run_dir),
            "run_directory": os.path.abspath(run_dir),
            "model": asdict(model_meta),
            "tokenizer": asdict(tok_meta),
            "environment": asdict(env),
            "configuration": asdict(config_record),
            "status": "INITIALIZED",
        }

        manifest_path = os.path.join(run_dir, "eval_manifest.json")
        tmp_path = manifest_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, manifest_path)

        return manifest

    @staticmethod
    def update_manifest_status(run_dir: str, status: str, summary: Optional[Dict[str, Any]] = None) -> None:
        """Update the status and summary metrics in eval_manifest.json atomically."""
        manifest_path = os.path.join(run_dir, "eval_manifest.json")
        if not os.path.exists(manifest_path):
            return

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        manifest["status"] = status
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        if summary:
            manifest["summary"] = summary

        tmp_path = manifest_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, manifest_path)
