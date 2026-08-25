"""
DPO Dataset Manifest Manager.
"""

import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from typing import Dict, List
from llm.dpo.data.models import DPODatasetManifest, DPOPreferencePair


class DPODatasetManifestManager:
    """Computes and writes dataset manifests for DPO datasets."""

    @staticmethod
    def compute_file_sha256(file_path: str) -> str:
        if not os.path.exists(file_path):
            return ""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(65536):
                sha256.update(chunk)
        return sha256.hexdigest()

    def generate_manifest(
        self,
        dataset_name: str,
        train_path: str,
        val_path: str,
        train_pairs: List[DPOPreferencePair],
        val_pairs: List[DPOPreferencePair],
    ) -> DPODatasetManifest:
        all_pairs = train_pairs + val_pairs
        domain_counts = dict(Counter(p.domain for p in all_pairs))
        source_counts = dict(Counter(p.source for p in all_pairs))

        return DPODatasetManifest(
            dataset_name=dataset_name,
            created_at=datetime.now(timezone.utc).isoformat(),
            total_pairs=len(all_pairs),
            train_pairs=len(train_pairs),
            val_pairs=len(val_pairs),
            domains=domain_counts,
            sources=source_counts,
            train_sha256=self.compute_file_sha256(train_path),
            val_sha256=self.compute_file_sha256(val_path),
        )

    def save_manifest(self, manifest: DPODatasetManifest, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "dataset_manifest.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest.to_dict(), f, indent=2)
        return path
