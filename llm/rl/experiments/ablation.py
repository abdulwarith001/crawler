"""
Ablation study suite for Stage 4 Verifiable Reasoning RL.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from ..trainer.trainer import VerifiableRLTrainer
from ..evaluate.evaluator import VRRLEvaluator, EvaluationMetrics


@dataclass
class AblationConfig:
    name: str
    overrides: Dict[str, Any]


class AblationRunner:
    """
    Executes controlled ablation studies (Reasoning ON/OFF, Retry ON/OFF, RL ON/OFF, KL ON/OFF, etc.).
    """

    DEFAULT_ABLATIONS = [
        AblationConfig(name="full_vrrl", overrides={}),
        AblationConfig(name="no_reasoning", overrides={"rl": {"train_reasoning": False}}),
        AblationConfig(name="no_retry", overrides={"attempts": {"max_attempts": 1}}),
        AblationConfig(name="no_kl", overrides={"retention": {"kl_weight": 0.0}}),
        AblationConfig(name="no_retention", overrides={"retention": {"lm_weight": 0.0}}),
        AblationConfig(name="binary_reward", overrides={"reward": {"mode": "binary"}}),
        AblationConfig(name="batched_updates", overrides={"training": {"update_mode": "batch", "batch_size": 4}}),
    ]

    @classmethod
    def apply_overrides(cls, base_config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
        cfg = deepcopy(base_config)
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
        return cfg
