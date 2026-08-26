"""
ReasoningEvaluator: Mathematical and Logical Reasoning Evaluation for Base Models.

Evaluates GSM8K and deterministic reasoning probes tracking exact numerical answer
extraction, failure rates, and token generation statistics.
"""

from dataclasses import dataclass
import json
import math
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional
import torch

from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer
from .contract import ErrorReconciliation


@dataclass
class ReasoningProblem:
    """Mathematical or logical reasoning problem instance."""
    id: str
    question: str
    ground_truth_answer: str
    solution_steps: Optional[str] = None
    category: str = "math"


class ReasoningEvaluator:
    """
    Evaluator for multi-step reasoning and mathematical benchmarks.
    """

    NUMERIC_REGEX = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)|(?:The answer is|####)\s*[:=]?\s*(-?[\d,]+(?:\.\d+)?)|(-?[\d,]+(?:\.\d+)?)")

    def __init__(
        self,
        model: GPTModel,
        tokenizer: Tokenizer,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype if device.type == "cuda" else torch.float32
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

    @classmethod
    def extract_numeric_answer(cls, text: str) -> Optional[str]:
        """
        Deterministically extract the final numerical answer from model generation.
        """
        if not text:
            return None

        # 1. Search for standard GSM8k "#### <number>" tag
        hash_match = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
        if hash_match:
            return hash_match.group(1).replace(",", "").strip()

        # 2. Search for LaTeX "\boxed{<number>}"
        box_match = re.search(r"\\boxed\{([^{}]+)\}", text)
        if box_match:
            cand = box_match.group(1).replace(",", "").strip()
            cand_num = re.search(r"(-?\d+(?:\.\d+)?)", cand)
            if cand_num:
                return cand_num.group(1)

        # 3. Search for "answer is <number>" or last number in text
        ans_match = re.findall(r"(?:answer is|is|=)\s*(-?[\d,]+(?:\.\d+)?)", text, re.IGNORECASE)
        if ans_match:
            return ans_match[-1].replace(",", "").strip()

        all_nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
        if all_nums:
            return all_nums[-1].replace(",", "").strip()

        return None

    def generate_greedy_completion(self, prompt: str) -> str:
        """
        Generates completion deterministically up to max_new_tokens.
        """
        input_ids = self.tokenizer.encode(prompt, allowed_special=True)
        max_ctx = self.model.model_config.context_length
        if len(input_ids) > max_ctx - self.max_new_tokens:
            input_ids = input_ids[-(max_ctx - self.max_new_tokens):]

        curr_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        generated_token_ids: List[int] = []

        self.model.eval()
        with torch.no_grad():
            for _ in range(self.max_new_tokens):
                with torch.amp.autocast(device_type=self.device.type, dtype=self.dtype):
                    logits = self.model(curr_tensor)

                next_token_logits = logits[0, -1, :]

                if self.temperature <= 0.0:
                    next_token = int(torch.argmax(next_token_logits).item())
                else:
                    scaled = next_token_logits / self.temperature
                    probs = torch.softmax(scaled, dim=-1)
                    next_token = int(torch.multinomial(probs, num_samples=1).item())

                generated_token_ids.append(next_token)

                # Check for stop tokens or document end
                eos_id = self.tokenizer.vocab.get("<|endofdoc|>")
                if eos_id is not None and next_token == eos_id:
                    break

                curr_tensor = torch.cat([curr_tensor, torch.tensor([[next_token]], device=self.device)], dim=1)
                if curr_tensor.shape[1] >= max_ctx:
                    break

        return self.tokenizer.decode(generated_token_ids, skip_special_tokens=True)

    def evaluate_dataset(
        self,
        dataset_path: str,
        benchmark_name: str = "gsm8k",
        limit: Optional[int] = None,
        on_progress: Optional[Callable[[int, int, float], None]] = None,
    ) -> Dict[str, Any]:
        """
        Runs mathematical reasoning evaluation across a dataset file.
        """
        problems: List[ReasoningProblem] = []

        if os.path.exists(dataset_path):
            with open(dataset_path, "r", encoding="utf-8") as f:
                if dataset_path.endswith(".jsonl"):
                    for idx, line in enumerate(f):
                        trimmed = line.strip()
                        if not trimmed:
                            continue
                        item = json.loads(trimmed)
                        q = item.get("question", item.get("prompt", ""))
                        a = str(item.get("answer", item.get("ground_truth", "")))
                        clean_a = self.extract_numeric_answer(a) or a
                        problems.append(
                            ReasoningProblem(
                                id=item.get("id", f"{benchmark_name}_{idx}"),
                                question=q,
                                ground_truth_answer=clean_a,
                                solution_steps=a,
                            )
                        )
                else:
                    items = json.load(f)
                    for idx, item in enumerate(items):
                        q = item.get("question", item.get("prompt", ""))
                        a = str(item.get("answer", item.get("ground_truth", "")))
                        clean_a = self.extract_numeric_answer(a) or a
                        problems.append(
                            ReasoningProblem(
                                id=item.get("id", f"{benchmark_name}_{idx}"),
                                question=q,
                                ground_truth_answer=clean_a,
                            )
                        )

        eval_problems = problems[:limit] if limit is not None else problems
        total = len(eval_problems)

        errors = ErrorReconciliation(total_scheduled=total)
        exact_correct = 0
        extracted_answers_count = 0
        total_gen_tokens = 0
        detailed_records = []

        start_time = time.time()

        for idx, prob in enumerate(eval_problems):
            try:
                prompt_text = f"Question: {prob.question}\nAnswer: "
                gen_text = self.generate_greedy_completion(prompt_text)
                extracted_ans = self.extract_numeric_answer(gen_text)

                tok_count = len(self.tokenizer.encode(gen_text, allowed_special=True))
                total_gen_tokens += tok_count

                is_correct = False
                if extracted_ans is not None:
                    extracted_answers_count += 1
                    # Normalize numbers for exact comparison (e.g. 42 == 42.0)
                    try:
                        is_correct = abs(float(extracted_ans) - float(prob.ground_truth_answer)) < 1e-4
                    except ValueError:
                        is_correct = (extracted_ans.strip().lower() == prob.ground_truth_answer.strip().lower())

                if is_correct:
                    exact_correct += 1

                errors.total_completed += 1

                detailed_records.append({
                    "id": prob.id,
                    "question": prob.question,
                    "ground_truth": prob.ground_truth_answer,
                    "extracted_answer": extracted_ans,
                    "is_correct": is_correct,
                    "generated_text": gen_text[:500],
                    "generated_tokens": tok_count,
                })

            except Exception as e:
                errors.total_failed += 1
                reason = type(e).__name__
                errors.failure_reasons[reason] = errors.failure_reasons.get(reason, 0) + 1

            interval = max(1, 25 if total <= 200 else 50)
            if (idx + 1) % interval == 0 or (idx + 1) == total:
                cur_acc = (exact_correct / max(1, idx + 1)) * 100
                print(
                    f"    ⏳ [{benchmark_name.upper()}] Problem {idx + 1:,}/{total:,} ({(idx + 1)/total * 100:.1f}%) | "
                    f"Correct: {exact_correct} | Accuracy: {cur_acc:.2f}%",
                    flush=True,
                )

            if on_progress and (idx + 1) % max(1, total // 10) == 0:
                cur_acc_f = exact_correct / max(1, idx + 1)
                on_progress(idx + 1, total, cur_acc_f)

        elapsed = max(0.001, time.time() - start_time)
        acc = exact_correct / max(1, errors.total_completed)
        extract_rate = extracted_answers_count / max(1, errors.total_completed)
        avg_tokens = total_gen_tokens / max(1, errors.total_completed)
        std_err = math.sqrt(acc * (1.0 - acc) / max(1, errors.total_completed)) if errors.total_completed > 0 else 0.0

        return {
            "benchmark_name": benchmark_name,
            "total_problems": total,
            "completed_problems": errors.total_completed,
            "exact_correct": exact_correct,
            "accuracy": round(acc, 4),
            "accuracy_std_err": round(std_err, 4),
            "extraction_rate": round(extract_rate, 4),
            "avg_generated_tokens": round(avg_tokens, 1),
            "elapsed_seconds": round(elapsed, 2),
            "decoding": {
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
            },
            "detailed_records": detailed_records[:100],  # sample up to 100
            "errors": {
                "total_scheduled": errors.total_scheduled,
                "total_completed": errors.total_completed,
                "total_failed": errors.total_failed,
                "failure_reasons": errors.failure_reasons,
            },
        }
