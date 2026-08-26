"""
Evaluation Contract & Schemas for Production Foundation Model Evaluation.

Defines immutable run structures, exception hierarchies, structured metric schemas,
and directory path resolvers for base model evaluation.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import os
from typing import Any, Dict, List, Optional, Tuple, Union


# ─── Exceptions ─────────────────────────────────────────────────────────────

class EvaluationError(Exception):
    """Base exception for all evaluation framework errors."""
    pass


class MissingTestSetError(EvaluationError):
    """Raised when a requested locked test asset is missing. Never fallback silently."""
    pass


class BenchmarkLoadError(EvaluationError):
    """Raised when a benchmark dataset cannot be loaded, verified, or parsed."""
    pass


class SandboxExecutionError(EvaluationError):
    """Raised when sandboxed code execution fails system security constraints."""
    pass


class ContaminationAuditError(EvaluationError):
    """Raised when contamination analysis fails or encounters malformed corpora."""
    pass


# ─── Dataclasses & Schemas ─────────────────────────────────────────────────

@dataclass
class ModelMetadata:
    """Detailed architectural metadata extracted from model checkpoint."""
    model_name: str
    model_version: str
    total_parameters: int
    trainable_parameters: int
    vocab_size: int
    context_length: int
    embedding_dim: int
    num_layers: int
    num_heads: int
    mlp_hidden_dim: int
    activation: str
    tie_embeddings: bool
    flash_attention: bool
    rotary_embeddings: bool
    checkpoint_path: str
    checkpoint_sha256: str
    checkpoint_step: int
    checkpoint_epoch: int
    training_tokens: Optional[int] = None


@dataclass
class TokenizerMetadata:
    """Metadata and integrity verification for the tokenizer."""
    tokenizer_path: str
    tokenizer_sha256: str
    vocab_size: int
    special_tokens: List[str]


@dataclass
class ExecutionEnvironment:
    """Hardware, software, and runtime reproducibility parameters."""
    timestamp_utc: str
    hostname: str
    platform: str
    python_version: str
    torch_version: str
    cuda_available: bool
    cuda_version: Optional[str]
    gpu_model: Optional[str]
    gpu_count: int
    device: str
    dtype: str
    seed: int
    git_commit_sha: Optional[str]
    git_is_dirty: bool


@dataclass
class EvaluationConfigRecord:
    """Evaluation suite configuration parameters and configuration hash."""
    config_dict: Dict[str, Any]
    config_sha256: str
    enabled_suites: List[str]
    split: str
    limit: Optional[int]
    batch_size: int


@dataclass
class ErrorReconciliation:
    """Structured error accounting to ensure no example is silently dropped."""
    total_scheduled: int = 0
    total_completed: int = 0
    total_failed: int = 0
    total_skipped: int = 0
    total_invalid: int = 0
    failure_reasons: Dict[str, int] = field(default_factory=dict)

    def reconcile(self) -> bool:
        """Verify that completed + failed + skipped + invalid == total_scheduled."""
        return (
            self.total_completed + self.total_failed + self.total_skipped + self.total_invalid
            == self.total_scheduled
        )


@dataclass
class DomainPerplexityResult:
    """Per-domain language modeling loss and perplexity."""
    domain: str
    token_count: int
    document_count: int
    cross_entropy_loss: float
    perplexity: float
    loss_std_err: Optional[float]
    token_percentage: float


@dataclass
class BenchmarkResult:
    """Standardized result schema for academic benchmark suites."""
    benchmark_name: str
    benchmark_version: str
    scoring_method: str  # 'conditional_log_likelihood' | 'length_normalized' | 'generative'
    split: str
    total_examples: int
    completed_examples: int
    correct_examples: int
    accuracy: float
    accuracy_std_err: float
    category_breakdown: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    errors: ErrorReconciliation = field(default_factory=ErrorReconciliation)


# ─── Run Directory Manager ─────────────────────────────────────────────────

class RunDirectoryManager:
    """
    Manages structured, immutable evaluation output directories.
    
    Layout:
        <base_dir>/<model_name>/<checkpoint_tag>/<run_id>/
    """

    def __init__(
        self,
        base_dir: str = "evaluations/base",
        model_name: str = "V2_GPT_MEDIUM",
        checkpoint_tag: str = "step_15000",
        seed: int = 42,
    ) -> None:
        self.base_dir = base_dir
        self.model_name = model_name
        self.checkpoint_tag = checkpoint_tag
        self.seed = seed

        # Clean, intuitive sequential structure: evaluations/base/v2/run-01, run-02, ...
        model_slug = "v2" if "v2" in self.model_name.lower() else self.model_name.lower()
        parent_dir = os.path.join(self.base_dir, model_slug)
        os.makedirs(parent_dir, exist_ok=True)

        existing = [
            d for d in os.listdir(parent_dir)
            if os.path.isdir(os.path.join(parent_dir, d)) and d.startswith("run-")
        ]
        run_numbers = []
        for d in existing:
            try:
                run_numbers.append(int(d.split("-")[1]))
            except Exception:
                pass
        next_num = max(run_numbers, default=0) + 1
        self.run_id = f"run-{next_num:02d}"
        self.run_dir = os.path.join(parent_dir, self.run_id)

        # Subdirectories for distinct evaluation pillars
        self.lm_dir = os.path.join(self.run_dir, "language_modeling")
        self.benchmarks_dir = os.path.join(self.run_dir, "benchmarks")
        self.reasoning_dir = os.path.join(self.run_dir, "reasoning")
        self.code_dir = os.path.join(self.run_dir, "code")
        self.context_dir = os.path.join(self.run_dir, "context_length")
        self.calibration_dir = os.path.join(self.run_dir, "calibration")
        self.diagnostics_dir = os.path.join(self.run_dir, "diagnostics")
        self.contamination_dir = os.path.join(self.run_dir, "contamination")

    def initialize_directories(self) -> str:
        """Create all isolated directory trees for this evaluation run."""
        for d in [
            self.run_dir,
            self.lm_dir,
            self.benchmarks_dir,
            self.reasoning_dir,
            self.code_dir,
            self.context_dir,
            self.calibration_dir,
            self.diagnostics_dir,
            self.contamination_dir,
        ]:
            os.makedirs(d, exist_ok=True)
        return self.run_dir


# ─── Hash Utilities ────────────────────────────────────────────────────────

def compute_file_sha256(file_path: str) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found for hash computation: {file_path}")
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_directory_sha256(dir_path: str) -> str:
    """Compute composite SHA-256 hex digest of all files in a directory."""
    if not os.path.exists(dir_path):
        raise FileNotFoundError(f"Directory not found for hash computation: {dir_path}")
    h = hashlib.sha256()
    for root, _, files in sorted(os.walk(dir_path)):
        for f in sorted(files):
            if f.startswith("."):
                continue
            fp = os.path.join(root, f)
            h.update(f.encode("utf-8"))
            with open(fp, "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
    return h.hexdigest()
