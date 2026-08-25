"""
Direct Preference Optimization (DPO) Architecture Package for Nylon V1 / V2 / V3.

Subpackages:
- llm.dpo.data: DPO Preference Pair Formatting, Dataset Encoding & Collation
- llm.dpo.loss: DPOLoss Bradley-Terry Mathematical Engine & Log-Prob Extraction
- llm.dpo.train: Dual-Model DPO Trainer, Optimizer & Manifest Generation
- llm.dpo.eval: DPO Preference Accuracy, Reward Margins & Benchmark Evaluators
"""

from llm.dpo.data import (
    DPOFormatter,
    DPODataset,
    DPODataCollator,
    dpo_collate_fn,
)
from llm.dpo.loss import DPOLoss
from llm.dpo.train import (
    DPOTrainer,
    DPOManifestGenerator,
)
from llm.dpo.eval import (
    DPOEvaluator,
    DPOMetricsTracker,
)

__all__ = [
    "DPOFormatter",
    "DPODataset",
    "DPODataCollator",
    "dpo_collate_fn",
    "DPOLoss",
    "DPOTrainer",
    "DPOManifestGenerator",
    "DPOEvaluator",
    "DPOMetricsTracker",
]
