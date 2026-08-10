"""
Evaluation metrics module computing aggregate evaluation statistics and per-category breakdowns.
"""

from typing import Any, Dict, List


def compute_aggregate_statistics(prompt_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute comprehensive aggregate evaluation metrics across all prompt execution results.
    
    Args:
        prompt_results: List of prompt execution dictionaries.
        
    Returns:
        Structured statistics dictionary.
    """
    total_prompts = len(prompt_results)
    if total_prompts == 0:
        return {
            "prompt_count": 0,
            "successful_prompts": 0,
            "failed_prompts": 0,
            "prompt_tokens": {"total": 0, "average": 0.0, "min": 0, "max": 0},
            "generated_tokens": {"total": 0, "average": 0.0, "min": 0, "max": 0},
            "generation": {"total_seconds": 0.0, "average_seconds": 0.0, "tokens_per_second": 0.0},
            "termination": {"eos_count": 0, "max_tokens_count": 0, "empty_generation_count": 0},
            "token_statistics": {"unique_generated_tokens": 0, "repeated_token_count": 0, "repetition_rate": 0.0},
            "decode": {"roundtrip_success_count": 0, "roundtrip_failure_count": 0},
            "categories": {},
        }

    successful = [r for r in prompt_results if r.get("successful", True)]
    failed = [r for r in prompt_results if not r.get("successful", True)]

    prompt_token_counts = [r["tokenization"]["prompt_token_count"] for r in successful if "tokenization" in r]
    gen_token_counts = [r["generation"]["generated_token_count"] for r in successful if "generation" in r]
    elapsed_times = [r["generation"]["elapsed_seconds"] for r in successful if "generation" in r]

    # Prompt token metrics
    total_prompt_tokens = sum(prompt_token_counts)
    avg_prompt_tokens = round(total_prompt_tokens / len(prompt_token_counts), 2) if prompt_token_counts else 0.0
    min_prompt_tokens = min(prompt_token_counts) if prompt_token_counts else 0
    max_prompt_tokens = max(prompt_token_counts) if prompt_token_counts else 0

    # Generated token metrics
    total_gen_tokens = sum(gen_token_counts)
    avg_gen_tokens = round(total_gen_tokens / len(gen_token_counts), 2) if gen_token_counts else 0.0
    min_gen_tokens = min(gen_token_counts) if gen_token_counts else 0
    max_gen_tokens = max(gen_token_counts) if gen_token_counts else 0

    # Timing metrics
    total_gen_seconds = round(sum(elapsed_times), 4)
    avg_gen_seconds = round(total_gen_seconds / len(elapsed_times), 4) if elapsed_times else 0.0
    overall_tok_per_sec = round(total_gen_tokens / total_gen_seconds, 2) if total_gen_seconds > 0 else 0.0

    # Termination metrics
    eos_count = sum(1 for r in successful if r.get("generation", {}).get("finish_reason") == "eos")
    max_tokens_count = sum(1 for r in successful if r.get("generation", {}).get("finish_reason") == "max_tokens")
    empty_gen_count = sum(1 for r in successful if r.get("generation", {}).get("generated_token_count", 0) == 0)

    # Token repetition metrics
    all_generated_token_ids = []
    for r in successful:
        if "tokenization" in r and "generated_ids" in r["tokenization"]:
            all_generated_token_ids.extend(r["tokenization"]["generated_ids"])

    unique_token_count = len(set(all_generated_token_ids))
    total_token_occurrences = len(all_generated_token_ids)
    repeated_token_count = total_token_occurrences - unique_token_count
    repetition_rate = round(repeated_token_count / total_token_occurrences, 4) if total_token_occurrences > 0 else 0.0

    # Roundtrip decoding checks
    roundtrip_success_count = sum(1 for r in successful if r.get("decode", {}).get("roundtrip_success", False))
    roundtrip_failure_count = len(successful) - roundtrip_success_count

    # Per-category metrics aggregation
    category_map: Dict[str, List[Dict[str, Any]]] = {}
    for r in prompt_results:
        cat = r.get("category", "uncategorized")
        category_map.setdefault(cat, []).append(r)

    category_stats = {}
    for cat_name, cat_results in category_map.items():
        cat_success = [r for r in cat_results if r.get("successful", True)]
        cat_prompt_tokens = [r["tokenization"]["prompt_token_count"] for r in cat_success if "tokenization" in r]
        cat_gen_tokens = [r["generation"]["generated_token_count"] for r in cat_success if "generation" in r]
        cat_elapsed = [r["generation"]["elapsed_seconds"] for r in cat_success if "generation" in r]

        c_tot_gen_tokens = sum(cat_gen_tokens)
        c_tot_seconds = sum(cat_elapsed)

        cat_ids = []
        for r in cat_success:
            if "tokenization" in r and "generated_ids" in r["tokenization"]:
                cat_ids.extend(r["tokenization"]["generated_ids"])

        c_rep_rate = round((len(cat_ids) - len(set(cat_ids))) / len(cat_ids), 4) if cat_ids else 0.0

        category_stats[cat_name] = {
            "prompt_count": len(cat_results),
            "successful_prompts": len(cat_success),
            "failed_prompts": len(cat_results) - len(cat_success),
            "average_prompt_tokens": round(sum(cat_prompt_tokens) / len(cat_prompt_tokens), 2) if cat_prompt_tokens else 0.0,
            "average_generated_tokens": round(c_tot_gen_tokens / len(cat_gen_tokens), 2) if cat_gen_tokens else 0.0,
            "average_generation_seconds": round(c_tot_seconds / len(cat_elapsed), 4) if cat_elapsed else 0.0,
            "tokens_per_second": round(c_tot_gen_tokens / c_tot_seconds, 2) if c_tot_seconds > 0 else 0.0,
            "eos_count": sum(1 for r in cat_success if r.get("generation", {}).get("finish_reason") == "eos"),
            "max_tokens_count": sum(1 for r in cat_success if r.get("generation", {}).get("finish_reason") == "max_tokens"),
            "empty_generation_count": sum(1 for r in cat_success if r.get("generation", {}).get("generated_token_count", 0) == 0),
            "repetition_rate": c_rep_rate,
        }

    return {
        "prompt_count": total_prompts,
        "successful_prompts": len(successful),
        "failed_prompts": len(failed),
        "prompt_tokens": {
            "total": total_prompt_tokens,
            "average": avg_prompt_tokens,
            "min": min_prompt_tokens,
            "max": max_prompt_tokens,
        },
        "generated_tokens": {
            "total": total_gen_tokens,
            "average": avg_gen_tokens,
            "min": min_gen_tokens,
            "max": max_gen_tokens,
        },
        "generation": {
            "total_seconds": total_gen_seconds,
            "average_seconds": avg_gen_seconds,
            "tokens_per_second": overall_tok_per_sec,
        },
        "termination": {
            "eos_count": eos_count,
            "max_tokens_count": max_tokens_count,
            "empty_generation_count": empty_gen_count,
        },
        "token_statistics": {
            "unique_generated_tokens": unique_token_count,
            "repeated_token_count": repeated_token_count,
            "repetition_rate": repetition_rate,
        },
        "decode": {
            "roundtrip_success_count": roundtrip_success_count,
            "roundtrip_failure_count": roundtrip_failure_count,
        },
        "categories": category_stats,
    }
