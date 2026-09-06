"""
Corpus Manifest & Token Accounting (Stage 8) generating single-source-of-truth corpus_manifest.json.
"""

from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, List, Optional


class CorpusManifestGenerator:
    """
    Stage 8: Generates standardized corpus_manifest.json metadata manifest
    with cumulative multi-source merging and split breakdown tracking.
    """

    @staticmethod
    def generate_manifest(
        output_path: str,
        tokenizer_info: Dict[str, Any],
        domain_reports: Dict[str, Dict[str, Any]],
        corpus_version: str = "v1.0",
        merge_existing: bool = True,
    ) -> Dict[str, Any]:
        """
        Synthesize complete pre-training corpus manifest, accumulating domains across incremental runs.
        
        Args:
            output_path: Path where corpus_manifest.json will be saved.
            tokenizer_info: Tokenizer metadata (path, vocab_size, dtype).
            domain_reports: Dictionary mapping domain_name -> sharder output report.
            corpus_version: Version identifier string.
            merge_existing: If True and output_path exists, merge new domain reports
                            into existing manifest rather than overwriting.
            
        Returns:
            Dictionary containing the complete manifest structure.
        """
        existing_manifest: Optional[Dict[str, Any]] = None
        if merge_existing and os.path.exists(output_path):
            try:
                with open(output_path, "r", encoding="utf-8") as f:
                    existing_manifest = json.load(f)
            except Exception:
                existing_manifest = None

        domains_summary: Dict[str, Any] = {}
        summary_stats: Dict[str, Any] = {
            "total_documents_ingested": 0,
            "total_documents_kept": 0,
            "exact_duplicates_removed": 0,
            "near_duplicates_removed": 0,
            "contaminated_documents_removed": 0,
            "tokens_per_shard": 50_000_000,
        }

        # Seed from existing manifest if present
        if existing_manifest and "domains" in existing_manifest:
            domains_summary = dict(existing_manifest.get("domains", {}))
            prev_sum = existing_manifest.get("summary", {})
            for k in summary_stats:
                if k in prev_sum:
                    summary_stats[k] = prev_sum[k]

        # Process and accumulate reports from the current execution
        for d_name, d_report in domain_reports.items():
            new_tokens = d_report.get("total_tokens", 0)
            new_docs_seen = d_report.get("documents_seen", 0)
            new_docs_kept = d_report.get("documents_kept", 0)
            new_exact_dups = d_report.get("dedup_stats", {}).get("exact_duplicates_removed", 0)
            new_near_dups = d_report.get("dedup_stats", {}).get("near_duplicates_removed", 0)
            new_contam = d_report.get("decontam_stats", {}).get("contaminated_documents_removed", 0)
            new_tokens_per_shard = d_report.get("tokens_per_shard", summary_stats["tokens_per_shard"])

            summary_stats["total_documents_ingested"] += new_docs_seen
            summary_stats["total_documents_kept"] += new_docs_kept
            summary_stats["exact_duplicates_removed"] += new_exact_dups
            summary_stats["near_duplicates_removed"] += new_near_dups
            summary_stats["contaminated_documents_removed"] += new_contam
            summary_stats["tokens_per_shard"] = new_tokens_per_shard

            # Extract new shard paths and split tracking
            raw_shards = d_report.get("shards", [])
            new_shard_paths: List[str] = []
            new_splits: Dict[str, Dict[str, int]] = {}

            for s in raw_shards:
                if isinstance(s, dict):
                    p = s.get("shard_path", "")
                    sp_name = s.get("split", "train")
                    s_toks = s.get("tokens", 0)
                else:
                    p = str(s)
                    sp_name = "train"
                    s_toks = 0
                
                if p:
                    new_shard_paths.append(p)
                    if sp_name not in new_splits:
                        new_splits[sp_name] = {"num_shards": 0, "tokens": 0}
                    new_splits[sp_name]["num_shards"] += 1
                    new_splits[sp_name]["tokens"] += s_toks

            if d_name in domains_summary:
                # Accumulate into existing domain
                existing_entry = domains_summary[d_name]
                existing_shards = existing_entry.get("shard_files", [])
                merged_shards = list(dict.fromkeys(existing_shards + new_shard_paths))

                # Double-counting protection on rerun
                if len(merged_shards) > len(existing_shards):
                    if not existing_shards:
                        domains_summary[d_name]["total_tokens"] = new_tokens
                    else:
                        domains_summary[d_name]["total_tokens"] = existing_entry.get("total_tokens", 0) + new_tokens
                elif not existing_shards:
                    domains_summary[d_name]["total_tokens"] = new_tokens

                domains_summary[d_name]["num_shards"] = len(merged_shards)
                domains_summary[d_name]["documents_kept"] = existing_entry.get("documents_kept", 0) + new_docs_kept
                domains_summary[d_name]["shard_files"] = merged_shards

                # Merge split breakdowns if available
                existing_splits = existing_entry.get("splits", {})
                for sp, sp_info in new_splits.items():
                    if sp not in existing_splits:
                        existing_splits[sp] = {"num_shards": 0, "tokens": 0}
                    existing_splits[sp]["num_shards"] += sp_info["num_shards"]
                    existing_splits[sp]["tokens"] += sp_info["tokens"]
                if existing_splits:
                    domains_summary[d_name]["splits"] = existing_splits
            else:
                # Brand new domain
                domain_entry: Dict[str, Any] = {
                    "total_tokens": new_tokens,
                    "percentage": 0.0,
                    "num_shards": len(new_shard_paths),
                    "documents_kept": new_docs_kept,
                    "shard_files": new_shard_paths,
                }
                if new_splits:
                    domain_entry["splits"] = new_splits
                domains_summary[d_name] = domain_entry

        # Recompute totals and percentage shares across all active accumulated domains
        overall_total_tokens = sum(d.get("total_tokens", 0) for d in domains_summary.values())
        overall_total_shards = sum(d.get("num_shards", 0) for d in domains_summary.values())

        for d_name in domains_summary:
            d_tok = domains_summary[d_name].get("total_tokens", 0)
            pct = round((d_tok / overall_total_tokens * 100.0), 2) if overall_total_tokens > 0 else 0.0
            domains_summary[d_name]["percentage"] = pct

        summary_stats["total_tokens"] = overall_total_tokens
        summary_stats["total_shards"] = overall_total_shards

        manifest_data = {
            "corpus_version": corpus_version,
            "created_at": existing_manifest.get("created_at") if existing_manifest else datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "tokenizer": tokenizer_info,
            "summary": summary_stats,
            "domains": domains_summary,
        }

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        tmp_output_path = output_path + ".tmp"
        with open(tmp_output_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)
        os.replace(tmp_output_path, output_path)

        return manifest_data
