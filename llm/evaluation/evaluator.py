"""
ModelEvaluator orchestrator running automated evaluation suites and producing step-isolated artifacts.
"""

import os
import sys
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import torch

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer

from llm.evaluation.generation_diagnostics import generate_tokens_with_diagnostics
from llm.evaluation.metadata import collect_evaluation_metadata, extract_checkpoint_step
from llm.evaluation.metrics import compute_aggregate_statistics
from llm.evaluation.serialization import (
    load_prompts_file,
    save_json_file,
    update_evaluation_manifest,
)
from llm.evaluation.token_utils import verify_decode_roundtrip


class ModelEvaluator:
    """
    Automated Model Evaluation & Benchmarking Orchestrator.
    """

    def __init__(
        self,
        checkpoint_path: str,
        tokenizer_path: str,
        output_dir: str = "evaluations/v1",
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.tokenizer_path = tokenizer_path
        self.output_dir = output_dir
        self.device = device if torch.cuda.is_available() or device == "cpu" else "cpu"

        self.tokenizer: Optional[Tokenizer] = None
        self.model: Optional[GPTModel] = None
        self.checkpoint_data: Optional[Dict[str, Any]] = None
        self.step: int = 0
        self.step_source: str = "unknown"

    def load_artifacts(self) -> None:
        """
        Load model checkpoint and tokenizer. Global failures raise exceptions.
        """
        if not os.path.exists(self.tokenizer_path):
            raise FileNotFoundError(f"Tokenizer directory '{self.tokenizer_path}' not found.")
        self.tokenizer = Tokenizer.load(self.tokenizer_path)

        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file '{self.checkpoint_path}' not found.")

        # Trusted local PyTorch checkpoint loading
        self.checkpoint_data = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        state_dict = (
            self.checkpoint_data["model_state_dict"]
            if isinstance(self.checkpoint_data, dict) and "model_state_dict" in self.checkpoint_data
            else self.checkpoint_data
        )

        self.step, self.step_source = extract_checkpoint_step(self.checkpoint_path, self.checkpoint_data)

        # Detect model configuration
        model_config = None
        if isinstance(self.checkpoint_data, dict) and "model_config" in self.checkpoint_data:
            ckpt_mc = self.checkpoint_data["model_config"]
            if hasattr(ckpt_mc, "vocab_size"):
                model_config = ckpt_mc
            elif isinstance(ckpt_mc, dict):
                from llm.config.model_config import ModelConfig
                try:
                    model_config = ModelConfig.from_dict(ckpt_mc)
                except Exception:
                    pass

        if model_config is None:
            preset = None
            ckpt_name = os.path.basename(self.checkpoint_path).lower()
            if "medium" in ckpt_name or "base" in ckpt_name:
                preset = "medium"
            elif "small" in ckpt_name:
                preset = "small"
            elif "large" in ckpt_name:
                preset = "large"
            else:
                preset = "tiny"

            context_len = 1024 if preset in ("medium", "base", "large") else 512
            vocab_size = len(self.tokenizer.vocab)
            model_config = get_preset(preset, vocab_size=vocab_size, context_length=context_len)

        self.model = GPTModel(model_config).to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def run_evaluation(
        self,
        prompts_file: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2,
        top_candidates_count: int = 10,
        limit: Optional[int] = None,
        category: Optional[str] = None,
        prompt_id: Optional[str] = None,
        overwrite: bool = False,
        seed: Optional[int] = None,
        verbose: bool = True,
    ) -> str:
        """
        Run complete evaluation suite over prompt set.
        """
        if self.model is None or self.tokenizer is None:
            self.load_artifacts()

        # Load and filter prompts
        prompts_data = load_prompts_file(prompts_file)
        all_prompts: List[Dict[str, Any]] = prompts_data.get("prompts", [])

        if category:
            all_prompts = [p for p in all_prompts if p.get("category", "").lower() == category.lower()]
        if prompt_id:
            all_prompts = [p for p in all_prompts if p.get("id") == prompt_id]
        if limit and limit > 0:
            all_prompts = all_prompts[:limit]

        if not all_prompts:
            raise ValueError("No prompts matched the specified filter criteria.")

        # Determine target step directory: evaluations/v1/step_<step>/
        step_dir_name = f"step_{self.step}"
        step_output_dir = os.path.join(self.output_dir, step_dir_name)

        if os.path.exists(step_output_dir) and not overwrite:
            raise FileExistsError(
                f"Evaluation directory '{step_output_dir}' already exists. "
                "Use --overwrite to intentionally replace existing evaluation results."
            )

        os.makedirs(step_output_dir, exist_ok=True)
        prompts_output_dir = os.path.join(step_output_dir, "prompts")
        os.makedirs(prompts_output_dir, exist_ok=True)

        started_at = datetime.now(timezone.utc).isoformat()
        start_time = time.perf_counter()

        prompt_results = []
        total_eval_prompts = len(all_prompts)

        if verbose:
            print(f"Loading checkpoint... ({os.path.basename(self.checkpoint_path)})")
            print(f"Loading tokenizer... ({len(self.tokenizer.vocab):,} tokens)")
            print(f"Loading model... (Step: {self.step})")
            print("\nEvaluation:")

        for idx, p_item in enumerate(all_prompts, start=1):
            pid = p_item["id"]
            p_cat = p_item.get("category", "general")
            p_str = p_item["prompt"]
            prompt_dir = os.path.join(prompts_output_dir, pid)
            os.makedirs(prompt_dir, exist_ok=True)

            try:
                # 1. Roundtrip decoding check
                roundtrip_ok, prompt_ids, decoded_prompt = verify_decode_roundtrip(self.tokenizer, p_str)

                # 2. Run generation with diagnostic collection
                diag_res = generate_tokens_with_diagnostics(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    prompt=p_str,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    top_candidates_count=top_candidates_count,
                    seed=seed,
                    device=self.device,
                )

                # 3. Compact result.json
                result_json = {
                    "id": pid,
                    "category": p_cat,
                    "prompt": p_str,
                    "successful": True,
                    "generation": {
                        "text": diag_res["full_text"],
                        "generated_text_only": diag_res["generated_text_only"],
                        "finish_reason": diag_res["finish_reason"],
                        "generated_token_count": diag_res["generated_token_count"],
                        "elapsed_seconds": diag_res["elapsed_seconds"],
                        "tokens_per_second": diag_res["tokens_per_second"],
                    },
                    "tokenization": {
                        "prompt_token_count": diag_res["prompt_token_count"],
                        "generated_token_count": diag_res["generated_token_count"],
                        "total_token_count": diag_res["total_token_count"],
                        "prompt_ids": diag_res["prompt_ids"],
                        "generated_ids": diag_res["generated_ids"],
                    },
                    "decode": {
                        "roundtrip_success": roundtrip_ok,
                        "original_prompt": p_str,
                        "decoded_prompt": decoded_prompt,
                    },
                }

                # 4. Detailed tokens.json
                tokens_json = {
                    "id": pid,
                    "prompt_tokens": diag_res["prompt_tokens"],
                    "generated_tokens": diag_res["generated_tokens"],
                }

                save_json_file(os.path.join(prompt_dir, "result.json"), result_json)
                save_json_file(os.path.join(prompt_dir, "tokens.json"), tokens_json)

                prompt_results.append(result_json)

                if verbose:
                    gen_toks = diag_res["generated_token_count"]
                    tok_s = diag_res["tokens_per_second"]
                    print(f"[{idx}/{total_eval_prompts}] {pid:<16} {gen_toks:>4} tokens   {tok_s:>5.1f} tok/s")

            except Exception as err:
                error_msg = f"{type(err).__name__}: {str(err)}"
                error_trace = traceback.format_exc()

                result_json = {
                    "id": pid,
                    "category": p_cat,
                    "prompt": p_str,
                    "successful": False,
                    "error": {
                        "message": error_msg,
                        "traceback": error_trace,
                    },
                }
                save_json_file(os.path.join(prompt_dir, "result.json"), result_json)
                prompt_results.append(result_json)

                if verbose:
                    print(f"[{idx}/{total_eval_prompts}] {pid:<16} FAILED: {error_msg}")

        completed_at = datetime.now(timezone.utc).isoformat()
        duration_seconds = time.perf_counter() - start_time

        # Save prompts.json copy
        save_json_file(os.path.join(step_output_dir, "prompts.json"), {"version": prompts_data.get("version", "1.0"), "prompts": all_prompts})

        # Calculate & save statistics.json
        stats_json = compute_aggregate_statistics(prompt_results)
        save_json_file(os.path.join(step_output_dir, "statistics.json"), stats_json)

        # Collect & save metadata.json
        eval_params = {
            "prompt_count": total_eval_prompts,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "repetition_penalty": repetition_penalty,
            "top_candidates": top_candidates_count,
            "seed": seed,
            "device": self.device,
        }
        metadata_json = collect_evaluation_metadata(
            checkpoint_path=self.checkpoint_path,
            checkpoint_data=self.checkpoint_data,
            model=self.model,
            tokenizer_path=self.tokenizer_path,
            tokenizer=self.tokenizer,
            prompt_file_path=prompts_file,
            eval_params=eval_params,
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=duration_seconds,
        )
        save_json_file(os.path.join(step_output_dir, "metadata.json"), metadata_json)

        # Update evaluations/v1/manifest.json
        val_loss = self.checkpoint_data.get("val_loss") if isinstance(self.checkpoint_data, dict) else None
        update_evaluation_manifest(
            output_base_dir=self.output_dir,
            step=self.step,
            step_dir_name=step_dir_name,
            created_at=completed_at,
            prompt_count=total_eval_prompts,
            validation_loss=float(val_loss) if val_loss is not None else None,
        )

        if verbose:
            print("\nEvaluation complete.")
            print(f"\nCheckpoint: step {self.step}")
            print(f"Prompts: {total_eval_prompts}")
            print(f"Successful: {stats_json['successful_prompts']}")
            print(f"Failed: {stats_json['failed_prompts']}")
            print(f"Generated tokens: {stats_json['generated_tokens']['total']:,}")
            print(f"Average tokens/prompt: {stats_json['generated_tokens']['average']}")
            print(f"Average generation speed: {stats_json['generation']['tokens_per_second']} tok/s")
            print(f"Empty generations: {stats_json['termination']['empty_generation_count']}")
            print(f"EOS terminations: {stats_json['termination']['eos_count']}")
            print(f"Roundtrip failures: {stats_json['decode']['roundtrip_failure_count']}")
            print(f"\nResults:\n{step_output_dir}/")

        return step_output_dir
