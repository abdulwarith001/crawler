"""
llm.evaluation package providing lab-grade model evaluation, benchmarking, and diagnostics for base foundation models.
"""

from .calibration import CalibrationEvaluator
from .code_evaluator import CodeEvaluator
from .contamination_auditor import ContaminationAuditor
from .context_evaluator import ContextEvaluator
from .contract import (
    BenchmarkResult,
    DomainPerplexityResult,
    ErrorReconciliation,
    EvaluationError,
    MissingTestSetError,
    ModelMetadata,
    RunDirectoryManager,
    TokenizerMetadata,
)
from .generation_diagnostics import generate_tokens_with_diagnostics
from .lm_harness import LanguageModelingHarness
from .manifest_builder import ManifestBuilder
from .mcq_engine import (
    MCQEngine,
    MultipleChoiceExample,
    MultipleChoicePrediction,
)
from .reasoning_evaluator import ReasoningEvaluator
from .report_generator import ReportGenerator

__all__ = [
    "CalibrationEvaluator",
    "CodeEvaluator",
    "ContaminationAuditor",
    "ContextEvaluator",
    "LanguageModelingHarness",
    "MCQEngine",
    "MultipleChoiceExample",
    "MultipleChoicePrediction",
    "ReasoningEvaluator",
    "ReportGenerator",
    "ManifestBuilder",
    "RunDirectoryManager",
    "ModelMetadata",
    "TokenizerMetadata",
    "BenchmarkResult",
    "DomainPerplexityResult",
    "ErrorReconciliation",
    "EvaluationError",
    "MissingTestSetError",
    "generate_tokens_with_diagnostics",
]
