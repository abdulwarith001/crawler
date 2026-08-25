"""
DPO Experiment Manifest Generator.
"""

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional


class DPOManifestGenerator:
    """
    Generates reproducible experiment manifests for Stage 3 DPO runs.
    """

    def __init__(self, output_dir: str = "checkpoints/dpo") -> None:
        self.output_dir = output_dir

    def generate_manifest(
        self,
        config: Any,
        global_step: int,
        best_eval_loss: float,
        training_duration_seconds: float,
        eval_metrics: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        manifest = {
            "manifest_version": "1.0",
            "stage": "stage_3_dpo",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "provenance": {
                "starting_checkpoint": getattr(config, "starting_checkpoint", ""),
                "reference_checkpoint": getattr(config, "reference_checkpoint", ""),
                "output_dir": self.output_dir,
            },
            "hyperparameters": {
                "dpo_beta": getattr(config, "beta", 0.1),
                "learning_rate": getattr(config, "learning_rate", 5e-6),
                "min_learning_rate": getattr(config, "min_learning_rate", 5e-7),
                "epochs": getattr(config, "epochs", 1),
                "micro_batch_size": getattr(config, "micro_batch_size", 2),
                "gradient_accumulation_steps": getattr(config, "gradient_accumulation_steps", 4),
                "effective_global_batch": getattr(config, "effective_global_batch", 16),
                "context_length": getattr(config, "context_length", 2048),
                "world_size": getattr(config, "world_size", 1),
            },
            "training_results": {
                "total_steps_completed": global_step,
                "best_eval_loss": best_eval_loss,
                "training_duration_seconds": training_duration_seconds,
            },
            "evaluation_results": eval_metrics or {},
        }
        return manifest

    def save_manifest(self, manifest: Dict[str, Any]) -> str:
        os.makedirs(self.output_dir, exist_ok=True)
        manifest_path = os.path.join(self.output_dir, "model_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return manifest_path
