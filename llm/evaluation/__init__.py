"""
llm.evaluation package providing model evaluation, benchmarking, and comparison capabilities.
"""

from .evaluator import ModelEvaluator
from .generation_diagnostics import generate_tokens_with_diagnostics
from .metadata import collect_evaluation_metadata, extract_checkpoint_step
from .metrics import compute_aggregate_statistics
from .serialization import load_prompts_file, save_json_file, update_evaluation_manifest
from .token_utils import decode_single_token, represent_token_string, verify_decode_roundtrip

__all__ = [
    "ModelEvaluator",
    "generate_tokens_with_diagnostics",
    "collect_evaluation_metadata",
    "extract_checkpoint_step",
    "compute_aggregate_statistics",
    "load_prompts_file",
    "save_json_file",
    "update_evaluation_manifest",
    "decode_single_token",
    "represent_token_string",
    "verify_decode_roundtrip",
]
