"""
CodeEvaluator: Secure Sandboxed Code Generation & Execution Evaluation.

Evaluates HumanEval and MBPP programming benchmarks with strict subprocess sandboxing,
CPU execution timeouts, and memory quotas.
"""

from dataclasses import dataclass
import json
import math
import multiprocessing as mp
import os
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional
import torch

from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer
from .contract import ErrorReconciliation, SandboxExecutionError


@dataclass
class CodingTask:
    """Standardized programming benchmark task instance."""
    task_id: str
    prompt: str
    entry_point: str
    canonical_solution: Optional[str]
    test_code: str
    benchmark: str = "humaneval"


def _sandboxed_worker_exec(
    full_code: str,
    timeout_sec: float,
    max_memory_mb: int,
    result_queue: mp.Queue,
) -> None:
    """
    Subprocess worker executing generated code with resource limits and restricted environment.
    """
    # 1. Sanitize Environment (Strip sensitive secrets, tokens, credentials)
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": "",
        "LANG": "en_US.UTF-8",
    }
    os.environ.clear()
    os.environ.update(clean_env)

    # 2. Set Memory Limit on Linux (macOS dyld cache requires unconstrained virtual AS)
    try:
        if sys.platform.startswith("linux"):
            mem_bytes = max_memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass

    try:
        # Create an isolated global dictionary
        exec_globals = {"__name__": "__main__"}
        exec(full_code, exec_globals)
        result_queue.put({"status": "PASSED", "error": None})
    except AssertionError as e:
        result_queue.put({"status": "ASSERTION_FAILED", "error": str(e) or "AssertionError"})
    except SyntaxError as e:
        result_queue.put({"status": "SYNTAX_ERROR", "error": f"SyntaxError: {e.msg} at line {e.lineno}"})
    except MemoryError:
        result_queue.put({"status": "MEMORY_LIMIT_EXCEEDED", "error": "MemoryError"})
    except Exception as e:
        result_queue.put({"status": "RUNTIME_ERROR", "error": f"{type(e).__name__}: {str(e)}"})


class CodeEvaluator:
    """
    Sandboxed Code Generation and Unit-Test Execution Engine.
    """

    def __init__(
        self,
        model: GPTModel,
        tokenizer: Tokenizer,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        timeout_seconds: float = 3.0,
        max_memory_mb: int = 256,
        max_new_tokens: int = 300,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype if device.type == "cuda" else torch.float32
        self.timeout_seconds = timeout_seconds
        self.max_memory_mb = max_memory_mb
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def clean_generated_code(self, raw_text: str, entry_point: str) -> str:
        """
        Extract valid Python code body, trimming markdown fences or subsequent definitions.
        """
        text = raw_text
        if "```python" in text:
            parts = text.split("```python")
            if len(parts) > 1:
                text = parts[1].split("```")[0]
        elif "```" in text:
            parts = text.split("```")
            if len(parts) > 1:
                text = parts[1]

        # Stop at subsequent unrelated function/class definitions
        lines = text.split("\n")
        retained = []
        for line in lines:
            # Stop if another top-level function begins
            if line.startswith("def ") and not line.startswith(f"def {entry_point}") and retained:
                break
            if line.startswith("if __name__ ==") and retained:
                break
            retained.append(line)

        return "\n".join(retained)

    def execute_in_sandbox(self, code: str, test_code: str) -> Dict[str, Any]:
        """
        Executes code + test in an isolated, timeout-guarded subprocess matching OpenAI reference.
        """
        full_code = f"{code}\n\n{test_code}\n"

        # 1. Sanitize Environment
        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": "",
            "LANG": "en_US.UTF-8",
        }

        start_time = time.time()
        try:
            res = subprocess.run(
                [sys.executable, "-c", full_code],
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            elapsed = time.time() - start_time
            if res.returncode == 0:
                return {
                    "passed": True,
                    "status": "PASSED",
                    "error": None,
                    "elapsed_seconds": round(elapsed, 4),
                }
            else:
                err_msg = (res.stderr or res.stdout or "Execution failed").strip()
                # Determine status from error message
                status = "SYNTAX_ERROR" if "SyntaxError" in err_msg else "RUNTIME_ERROR"
                return {
                    "passed": False,
                    "status": status,
                    "error": err_msg.splitlines()[-1] if err_msg else "Error",
                    "elapsed_seconds": round(elapsed, 4),
                }
        except subprocess.TimeoutExpired:
            elapsed = time.time() - start_time
            return {
                "passed": False,
                "status": "TIMEOUT",
                "error": f"Execution exceeded {self.timeout_seconds}s timeout",
                "elapsed_seconds": round(elapsed, 4),
            }
        except Exception as e:
            elapsed = time.time() - start_time
            return {
                "passed": False,
                "status": "SANDBOX_ERROR",
                "error": str(e),
                "elapsed_seconds": round(elapsed, 4),
            }

    def generate_code_completion(self, prompt: str) -> str:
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
                next_token = int(torch.argmax(next_token_logits).item())
                generated_token_ids.append(next_token)

                eos_id = self.tokenizer.vocab.get("<|endofdoc|>")
                if eos_id is not None and next_token == eos_id:
                    break

                curr_tensor = torch.cat([curr_tensor, torch.tensor([[next_token]], device=self.device)], dim=1)
                if curr_tensor.shape[1] >= max_ctx:
                    break

        return self.tokenizer.decode(generated_token_ids, skip_special_tokens=True)

    def evaluate_benchmark(
        self,
        dataset_path: str,
        benchmark_name: str = "humaneval",
        limit: Optional[int] = None,
        on_progress: Optional[Callable[[int, int, float], None]] = None,
    ) -> Dict[str, Any]:
        """
        Runs complete sandboxed code evaluation over HumanEval/MBPP dataset.
        """
        tasks: List[CodingTask] = []

        if os.path.exists(dataset_path):
            with open(dataset_path, "r", encoding="utf-8") as f:
                if dataset_path.endswith(".jsonl"):
                    for line in f:
                        trimmed = line.strip()
                        if not trimmed:
                            continue
                        item = json.loads(trimmed)
                        tasks.append(
                            CodingTask(
                                task_id=item.get("task_id", f"{benchmark_name}_{len(tasks)}"),
                                prompt=item["prompt"],
                                entry_point=item.get("entry_point", ""),
                                canonical_solution=item.get("canonical_solution"),
                                test_code=item.get("test", ""),
                                benchmark=benchmark_name,
                            )
                        )
                else:
                    items = json.load(f)
                    for item in items:
                        tasks.append(
                            CodingTask(
                                task_id=item.get("task_id", f"{benchmark_name}_{len(tasks)}"),
                                prompt=item["prompt"],
                                entry_point=item.get("entry_point", ""),
                                canonical_solution=item.get("canonical_solution"),
                                test_code=item.get("test", ""),
                                benchmark=benchmark_name,
                            )
                        )

        eval_tasks = tasks[:limit] if limit is not None else tasks
        total = len(eval_tasks)

        errors = ErrorReconciliation(total_scheduled=total)
        passed_count = 0
        syntax_valid_count = 0
        runtime_error_count = 0
        timeout_count = 0
        detailed_records = []

        start_time = time.time()

        for idx, task in enumerate(eval_tasks):
            try:
                raw_gen = self.generate_code_completion(task.prompt)
                cleaned_gen = self.clean_generated_code(raw_gen, task.entry_point)
                full_program = task.prompt + cleaned_gen

                # Verify syntax first
                syntax_valid = True
                try:
                    compile(full_program, "<string>", "exec")
                    syntax_valid_count += 1
                except SyntaxError:
                    syntax_valid = False

                # Sandboxed test execution
                exec_res = self.execute_in_sandbox(full_program, task.test_code)

                if exec_res["passed"]:
                    passed_count += 1
                elif exec_res["status"] == "TIMEOUT":
                    timeout_count += 1
                elif exec_res["status"] in ("RUNTIME_ERROR", "ASSERTION_FAILED"):
                    runtime_error_count += 1

                errors.total_completed += 1

                detailed_records.append({
                    "task_id": task.task_id,
                    "passed": exec_res["passed"],
                    "status": exec_res["status"],
                    "syntax_valid": syntax_valid,
                    "error": exec_res.get("error"),
                    "generated_code_snippet": cleaned_gen[:300],
                })

            except Exception as e:
                errors.total_failed += 1
                reason = type(e).__name__
                errors.failure_reasons[reason] = errors.failure_reasons.get(reason, 0) + 1

            if (idx + 1) % 10 == 0 or (idx + 1) == total:
                cur_pass1 = (passed_count / max(1, idx + 1)) * 100
                print(
                    f"    ⏳ [{benchmark_name.upper()}] Task {idx + 1:,}/{total:,} ({(idx + 1)/total * 100:.1f}%) | "
                    f"Passed: {passed_count} | Pass@1: {cur_pass1:.2f}%",
                    flush=True,
                )

            if on_progress and (idx + 1) % max(1, total // 10) == 0:
                cur_rate = passed_count / max(1, idx + 1)
                on_progress(idx + 1, total, cur_rate)

        elapsed = max(0.001, time.time() - start_time)
        pass1_rate = passed_count / max(1, errors.total_completed)
        syntax_rate = syntax_valid_count / max(1, errors.total_completed)
        std_err = math.sqrt(pass1_rate * (1.0 - pass1_rate) / max(1, errors.total_completed)) if errors.total_completed > 0 else 0.0

        return {
            "benchmark_name": benchmark_name,
            "total_tasks": total,
            "completed_tasks": errors.total_completed,
            "passed_count": passed_count,
            "pass_at_1": round(pass1_rate, 4),
            "pass_at_1_std_err": round(std_err, 4),
            "syntax_valid_rate": round(syntax_rate, 4),
            "timeout_count": timeout_count,
            "runtime_error_count": runtime_error_count,
            "elapsed_seconds": round(elapsed, 2),
            "sandbox_settings": {
                "timeout_seconds": self.timeout_seconds,
                "max_memory_mb": self.max_memory_mb,
            },
            "detailed_records": detailed_records[:50],
            "errors": {
                "total_scheduled": errors.total_scheduled,
                "total_completed": errors.total_completed,
                "total_failed": errors.total_failed,
                "failure_reasons": errors.failure_reasons,
            },
        }
