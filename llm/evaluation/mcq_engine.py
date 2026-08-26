"""
MCQEngine: Generic Log-Likelihood Multiple-Choice Evaluation Engine for Base Models.

Evaluates pre-SFT base autoregressive language models using conditional log-likelihood
probability scoring over candidate choices.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F

from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer
from .contract import BenchmarkResult, ErrorReconciliation


@dataclass
class MultipleChoiceExample:
    """Standardized multiple choice benchmark problem instance."""
    id: str
    prompt: str
    choices: List[str]
    gold_index: int
    category: Optional[str] = "general"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MultipleChoicePrediction:
    """Scored outcome of a single multiple choice problem."""
    example_id: str
    category: str
    gold_index: int
    predicted_index: int
    is_correct: bool
    choice_scores: List[float]
    choice_log_probs: List[float]
    choice_token_counts: List[int]
    confidence: float
    elapsed_ms: float


class MCQEngine:
    """
    Log-Likelihood Multiple-Choice Scoring Engine.
    
    Computes log P(choice | context) across candidate answer strings using the base model's
    next-token conditional probability distribution.
    """

    def __init__(
        self,
        model: GPTModel,
        tokenizer: Tokenizer,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        scoring_policy: str = "length_normalized",  # 'length_normalized' | 'raw_sum'
        batch_size: int = 1,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype if device.type == "cuda" else torch.float32
        self.scoring_policy = scoring_policy
        self.batch_size = batch_size

    def score_single_example(self, example: MultipleChoiceExample) -> MultipleChoicePrediction:
        """
        Evaluate log-probabilities for all candidate choices of a single example.
        """
        prompt_text = example.prompt
        # Tokenize the prompt prefix alone to determine prefix token length
        prompt_tokens = self.tokenizer.encode(prompt_text, allowed_special=True)
        prefix_len = len(prompt_tokens)

        choice_scores: List[float] = []
        choice_log_probs: List[float] = []
        choice_token_counts: List[int] = []

        self.model.eval()

        with torch.no_grad():
            for choice_text in example.choices:
                # Format full text with leading whitespace convention if needed
                full_text = prompt_text + choice_text
                full_tokens = self.tokenizer.encode(full_text, allowed_special=True)

                num_choice_tokens = len(full_tokens) - prefix_len
                if num_choice_tokens <= 0:
                    # Fallback if choice tokenized to empty
                    full_tokens = prompt_tokens + self.tokenizer.encode(" " + choice_text, allowed_special=True)
                    num_choice_tokens = len(full_tokens) - prefix_len

                num_choice_tokens = max(1, num_choice_tokens)
                choice_token_counts.append(num_choice_tokens)

                # Convert to tensor and bound by model context length
                max_ctx = self.model.model_config.context_length
                if len(full_tokens) > max_ctx:
                    full_tokens = full_tokens[-max_ctx:]
                    prefix_len = max(0, len(full_tokens) - num_choice_tokens)

                input_tensor = torch.tensor([full_tokens], dtype=torch.long, device=self.device)

                if self.device.type == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=self.dtype):
                        logits = self.model(input_tensor)
                else:
                    logits = self.model(input_tensor)

                # Log-softmax over vocabulary
                log_probs = F.log_softmax(logits[0], dim=-1)  # (L, V)

                # Choice tokens start at index prefix_len
                # In autoregressive models, position (pos - 1) predicts token at pos
                choice_token_log_probs = []
                for pos in range(prefix_len, len(full_tokens)):
                    target_token_id = full_tokens[pos]
                    pred_logit_pos = pos - 1
                    token_log_prob = log_probs[pred_logit_pos, target_token_id].item()
                    choice_token_log_probs.append(token_log_prob)

                raw_sum = sum(choice_token_log_probs) if choice_token_log_probs else -1e9
                choice_log_probs.append(raw_sum)

                if self.scoring_policy == "length_normalized":
                    score = raw_sum / max(1, len(choice_token_log_probs))
                else:
                    score = raw_sum

                choice_scores.append(score)

        # Select choice with highest score
        predicted_idx = int(np.argmax(choice_scores))
        is_correct = (predicted_idx == example.gold_index)

        # Probabilistic confidence (Softmax over choice scores)
        max_s = max(choice_scores)
        exp_scores = [math.exp(s - max_s) for s in choice_scores]
        conf = exp_scores[predicted_idx] / max(1e-9, sum(exp_scores))

        return MultipleChoicePrediction(
            example_id=example.id,
            category=example.category or "general",
            gold_index=example.gold_index,
            predicted_index=predicted_idx,
            is_correct=is_correct,
            choice_scores=choice_scores,
            choice_log_probs=choice_log_probs,
            choice_token_counts=choice_token_counts,
            confidence=round(conf, 4),
            elapsed_ms=0.0,
        )

    def evaluate_benchmark(
        self,
        benchmark_name: str,
        benchmark_version: str,
        examples: List[MultipleChoiceExample],
        split: str = "validation",
        limit: Optional[int] = None,
        on_progress: Optional[Callable[[int, int, float], None]] = None,
    ) -> BenchmarkResult:
        """
        Evaluate a complete multiple choice benchmark suite.
        """
        eval_examples = examples[:limit] if limit is not None else examples
        total = len(eval_examples)

        errors = ErrorReconciliation(total_scheduled=total)
        predictions: List[MultipleChoicePrediction] = []
        correct_count = 0

        categories: Dict[str, Dict[str, int]] = {}

        for idx, ex in enumerate(eval_examples):
            try:
                pred = self.score_single_example(ex)
                predictions.append(pred)
                errors.total_completed += 1

                cat = ex.category or "general"
                if cat not in categories:
                    categories[cat] = {"correct": 0, "total": 0}
                categories[cat]["total"] += 1

                if pred.is_correct:
                    correct_count += 1
                    categories[cat]["correct"] += 1

            except Exception as e:
                errors.total_failed += 1
                reason = type(e).__name__
                errors.failure_reasons[reason] = errors.failure_reasons.get(reason, 0) + 1

            interval = max(1, 25 if total <= 200 else 100)
            if (idx + 1) % interval == 0 or (idx + 1) == total:
                cur_acc = (correct_count / max(1, idx + 1)) * 100
                print(
                    f"    ⏳ [{benchmark_name.upper()}] Progress: {idx + 1:,}/{total:,} ({(idx + 1)/total * 100:.1f}%) | "
                    f"Accuracy: {cur_acc:.2f}%",
                    flush=True,
                )

            if on_progress and (idx + 1) % max(1, total // 20) == 0:
                cur_acc_f = correct_count / max(1, idx + 1)
                on_progress(idx + 1, total, cur_acc_f)

        acc = correct_count / max(1, errors.total_completed)
        std_err = math.sqrt(acc * (1.0 - acc) / max(1, errors.total_completed)) if errors.total_completed > 0 else 0.0

        cat_breakdown: Dict[str, Dict[str, Any]] = {}
        for cat, data in sorted(categories.items()):
            c_acc = data["correct"] / max(1, data["total"])
            cat_breakdown[cat] = {
                "correct": data["correct"],
                "total": data["total"],
                "accuracy": round(c_acc, 4),
            }

        return BenchmarkResult(
            benchmark_name=benchmark_name,
            benchmark_version=benchmark_version,
            scoring_method=f"conditional_log_likelihood_{self.scoring_policy}",
            split=split,
            total_examples=total,
            completed_examples=errors.total_completed,
            correct_examples=correct_count,
            accuracy=round(acc, 4),
            accuracy_std_err=round(std_err, 4),
            category_breakdown=cat_breakdown,
            errors=errors,
        )
