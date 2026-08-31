"""
Corpus Manifest & Token Accounting (Stage 8) generating single-source-of-truth corpus_manifest.json.
"""

from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, List, Optional


class CorpusManifestGenerator:
    """
    Stage 8: Generates standardized corpus_manifest.json metadata manifest.
    """

    @staticmethod
    def generate_manifest(
        output_path: str,
        tokenizer_info: Dict[str, Any],
        domain_reports: Dict[str, Dict[str, Any]],
        corpus_version: str = "v1.0",
    ) -> Dict[str, Any]:
        """
        Synthesize complete pre-training corpus manifest.
        
        Args:
            output_path: Path where corpus_manifest.json will be saved.
            tokenizer_info: Tokenizer metadata (path, vocab_size, dtype).
            domain_reports: Dictionary mapping domain_name -> sharder output report.
            corpus_version: Version identifier string.
            
        Returns:
            Dictionary containing the complete manifest structure.
        """
        total_tokens = sum(r.get("total_tokens", 0) for r in domain_reports.values())
        total_shards = sum(r.get("total_shards", 0) for r in domain_reports.values())
        total_docs_seen = sum(r.get("documents_seen", 0) for r in domain_reports.values())
        total_docs_kept = sum(r.get("documents_kept", 0) for r in domain_reports.values())
        total_exact_dups = sum(r.get("dedup_stats", {}).get("exact_duplicates_removed", 0) for r in domain_reports.values())
        total_near_dups = sum(r.get("dedup_stats", {}).get("near_duplicates_removed", 0) for r in domain_reports.values())
        total_contam = sum(r.get("decontam_stats", {}).get("contaminated_documents_removed", 0) for r in domain_reports.values())

        # Compile domain level statistics
        domains_summary: Dict[str, Any] = {}
        for d_name, d_report in domain_reports.items():
            d_tokens = d_report.get("total_tokens", 0)
            pct = round((d_tokens / total_tokens * 100.0), 2) if total_tokens > 0 else 0.0
            shards_list = [s["shard_path"] for s in d_report.get("shards", [])]

            domains_summary[d_name] = {
                "total_tokens": d_tokens,
                "percentage": pct,
                "num_shards": d_report.get("total_shards", 0),
                "documents_kept": d_report.get("documents_kept", 0),
                "shard_files": shards_list,
            }

        manifest_data = {
            "corpus_version": corpus_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "tokenizer": tokenizer_info,
            "summary": {
                "total_tokens": total_tokens,
                "total_shards": total_shards,
                "tokens_per_shard": domain_reports[list(domain_reports.keys())[0]].get("tokens_per_shard", 50000000) if domain_reports else 50000000,
                "total_documents_ingested": total_docs_seen,
                "total_documents_kept": total_docs_kept,
                "exact_duplicates_removed": total_exact_dups,
                "near_duplicates_removed": total_near_dups,
                "contaminated_documents_removed": total_contam,
            },
            "domains": domains_summary,
        }

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)

        return manifest_data
