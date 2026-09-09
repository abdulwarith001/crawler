#!/usr/bin/env python3
"""
CLI Tool: Automated Verifiable RL Dataset Compiler.

Compiles a unified, verified RL dataset conforming to the 4-Pillar Stage 4 mixture:
- 35% Tool & Function Calling (from output/custom_tools/anneal.jsonl)
- 25% Instruction Following & Constraints (from output/sft/raw_cache/synthetic_constraints.jsonl)
- 20% Coding & Algorithms (from Google Research MBPP dataset with Python assertions)
- 20% Mathematics & Reasoning (from OpenAI GSM8K dataset with exact numeric ground truths)

Usage:
    PYTHONPATH=. python3 cli/rl/data/build_rl_dataset.py --config config/yaml/rl/rl_data.yaml
    PYTHONPATH=. python3 cli/rl/data/build_rl_dataset.py --config config/yaml/rl/rl_data.yaml --target 5000 --output_dir output/rl
"""

import argparse
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from llm.rl.problems.base import Problem, Domain
from llm.rl.verifiers.tools import ToolCallingVerifier
from llm.rl.verifiers.constraints import ConstraintVerifier


DEFAULT_MBPP_URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
DEFAULT_GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl"


def download_if_needed(url: str, dest_path: str, timeout: int = 15) -> str:
    """Downloads a dataset file if not already cached locally."""
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return dest_path

    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    print(f"📥 Downloading dataset from: {url} -> {dest_path}")
    req = urllib.request.Request(url, headers={"User-Agent": "Nylon-RL-Compiler/1.0"})
    
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            with open(dest_path, "wb") as f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
    except Exception as err:
        print(f"⚠️ Warning: Download failed from {url}: {err}")
        if os.path.exists(dest_path):
            os.remove(dest_path)
        raise err

    return dest_path


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def write_jsonl(records: List[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class RLDatasetBuilder:
    """Compiles multi-domain verifiable RL problems using YAML configuration or defaults."""

    def __init__(
        self,
        seed: int = 42,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config = config or {}
        self.rng = random.Random(seed)

        cache_dir = self.config.get("cache_dir", "output/rl/cache")
        pillars_cfg = self.config.get("pillars", {})

        # 1. Tools config
        self.tools_path = pillars_cfg.get("tools", {}).get("source_path", "output/custom_tools/anneal.jsonl")

        # 2. Constraints config
        self.constraints_path = pillars_cfg.get("constraints", {}).get(
            "source_path", "output/sft/raw_cache/synthetic_constraints.jsonl"
        )

        # 3. Coding config (MBPP)
        self.coding_url = pillars_cfg.get("coding", {}).get("source_url", DEFAULT_MBPP_URL)
        self.coding_path = pillars_cfg.get("coding", {}).get(
            "cache_path", os.path.join(cache_dir, "mbpp.jsonl")
        )

        # 4. Mathematics config (GSM8K)
        self.math_url = pillars_cfg.get("mathematics", {}).get("source_url", DEFAULT_GSM8K_URL)
        self.math_path = pillars_cfg.get("mathematics", {}).get(
            "cache_path", os.path.join(cache_dir, "gsm8k.jsonl")
        )

        self.tool_verifier = ToolCallingVerifier()

    def build_tool_problems(self, target_count: int) -> List[Problem]:
        """Converts anneal tool trajectories into verifiable RL tool problems."""
        raw_records = load_jsonl(self.tools_path)
        if not raw_records:
            return []

        self.rng.shuffle(raw_records)
        problems: List[Problem] = []

        for rec in raw_records:
            turns = rec.get("turns", [])
            if len(turns) < 2:
                continue

            user_prompt = turns[0].get("content", "").strip()
            asst_resp = turns[1].get("content", "").strip()
            if not user_prompt:
                continue

            call_policy = rec.get("call_policy", "required")
            scenario_type = rec.get("scenario_type", "single_call")
            available_tools = rec.get("available_tools", [])

            # Extract ground-truth calls from assistant response
            extracted = self.tool_verifier.extract_tool_calls(asst_resp)
            expected_calls = []
            for c in extracted:
                if c.name and c.arguments is not None:
                    expected_calls.append({"name": c.name, "arguments": c.arguments})

            if call_policy == "required" and not expected_calls:
                continue

            # Assign difficulty level
            if scenario_type == "parallel_calls" or len(expected_calls) > 1:
                level = 3
            elif scenario_type == "hard_negative" or call_policy == "prohibited":
                level = 2
            else:
                level = 1

            verifier_config: Dict[str, Any] = {
                "call_policy": call_policy,
                "available_tools": available_tools,
                "expected_calls": expected_calls,
                "scenario_type": scenario_type,
            }

            prob = Problem(
                id=f"rl_tool_{rec.get('id', len(problems))}",
                domain=Domain.TOOLS.value,
                prompt=user_prompt,
                level=level,
                metadata={"scenario_type": scenario_type, "asst_ground_truth": asst_resp},
                verifier_config=verifier_config,
            )
            problems.append(prob)

            if len(problems) >= target_count:
                break

        return problems

    def build_constraint_problems(self, target_count: int) -> List[Problem]:
        """Converts synthetic constraint records into verifiable RL constraint problems."""
        raw_records = load_jsonl(self.constraints_path)

        # Auto-generate if not present on disk
        if not raw_records:
            try:
                from llm.sft.data.constraints.synthetic_constraints import generate_dataset
                raw_records = generate_dataset(target=max(target_count * 2, 200), seed=42)
            except Exception:
                raw_records = []

        if not raw_records:
            return []

        self.rng.shuffle(raw_records)
        problems: List[Problem] = []

        for rec in raw_records:
            msgs = rec.get("messages", [])
            meta = rec.get("metadata", {})
            cat = meta.get("category", "")

            sys_msg = next((m["content"] for m in msgs if m.get("role") == "system"), "")
            usr_msg = next((m["content"] for m in msgs if m.get("role") == "user"), "")
            asst_resp = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")

            if not usr_msg:
                continue

            prompt = f"{sys_msg}\n\n{usr_msg}".strip() if sys_msg else usr_msg
            verifier_config: Dict[str, Any] = {}

            if cat == "forbidden_terms":
                verifier_config["negative_constraints"] = meta.get("forbidden_terms", [])
            elif cat == "list":
                verifier_config["exact_bullet_points"] = meta.get("exact_items", 3)
            elif cat == "word_limit":
                verifier_config["max_words"] = meta.get("max_words", 50)
            elif cat in ("json", "yaml"):
                verifier_config["format"] = "json" if cat == "json" else "yaml"
            elif cat == "required_terms":
                verifier_config["required_phrases"] = meta.get("required_terms", [])
            else:
                if "forbidden_terms" in meta:
                    verifier_config["negative_constraints"] = meta["forbidden_terms"]
                elif "exact_items" in meta:
                    verifier_config["exact_bullet_points"] = meta["exact_items"]
                elif "max_words" in meta:
                    verifier_config["max_words"] = meta["max_words"]
                else:
                    continue

            if not verifier_config:
                continue

            diff = meta.get("difficulty", "medium")
            level = 1 if diff == "easy" else (3 if diff == "hard" else 2)

            prob = Problem(
                id=f"rl_cstr_{rec.get('id', len(problems))}",
                domain=Domain.CONSTRAINTS.value,
                prompt=prompt,
                level=level,
                metadata={"category": cat, "ground_truth": asst_resp},
                verifier_config=verifier_config,
            )
            problems.append(prob)

            if len(problems) >= target_count:
                break

        return problems

    def build_coding_problems(self, target_count: int) -> List[Problem]:
        """Pulls and parses Google Research MBPP coding problems with assertion test suites."""
        if not os.path.exists(self.coding_path):
            try:
                download_if_needed(self.coding_url, self.coding_path)
            except Exception as e:
                print(f"⚠️ Unable to download MBPP: {e}")

        raw_records = load_jsonl(self.coding_path)
        if not raw_records:
            return []

        self.rng.shuffle(raw_records)
        problems: List[Problem] = []

        while len(problems) < target_count:
            for rec in raw_records:
                prompt_text = rec.get("text", "").strip()
                test_list = rec.get("test_list", [])
                if not prompt_text or not test_list:
                    continue

                test_code = "\n".join(test_list)
                task_id = rec.get("task_id", len(problems))
                suffix = f"_{len(problems)}" if len(problems) >= len(raw_records) else ""

                prob = Problem(
                    id=f"rl_mbpp_{task_id}{suffix}",
                    domain=Domain.CODING.value,
                    prompt=f"{prompt_text}\nYour code should satisfy the tests.",
                    level=2,
                    metadata={
                        "task_id": task_id,
                        "reference_code": rec.get("code", ""),
                        "test_list": test_list,
                    },
                    verifier_config={"test_code": test_code},
                )
                problems.append(prob)
                if len(problems) >= target_count:
                    break

        return problems

    def build_math_problems(self, target_count: int) -> List[Problem]:
        """Pulls and parses OpenAI GSM8K multi-step math problems with numeric ground truths."""
        if not os.path.exists(self.math_path):
            try:
                download_if_needed(self.math_url, self.math_path)
            except Exception as e:
                print(f"⚠️ Unable to download GSM8K: {e}")

        raw_records = load_jsonl(self.math_path)
        if not raw_records:
            return []

        self.rng.shuffle(raw_records)
        problems: List[Problem] = []

        while len(problems) < target_count:
            for idx, rec in enumerate(raw_records):
                question = rec.get("question", "").strip()
                answer_full = rec.get("answer", "").strip()
                if not question or not answer_full:
                    continue

                # GSM8K ground truth ends with #### <number>
                match = re.search(r"####\s*(-?[0-9,]+(?:\.[0-9]+)?)", answer_full)
                if not match:
                    continue

                ground_truth = match.group(1).replace(",", "").strip()
                suffix = f"_{len(problems)}" if len(problems) >= len(raw_records) else ""

                prob = Problem(
                    id=f"rl_gsm8k_{idx}{suffix}",
                    domain=Domain.MATHEMATICS.value,
                    prompt=f"{question}\nSolve this step by step and present your final answer clearly.",
                    level=2,
                    metadata={
                        "ground_truth": ground_truth,
                        "full_solution": answer_full,
                    },
                    verifier_config={"mode": "numeric"},
                )
                problems.append(prob)
                if len(problems) >= target_count:
                    break

        return problems

    def compile_mixture(
        self,
        total_count: int = 1000,
        tools_ratio: float = 0.35,
        constraints_ratio: float = 0.25,
        coding_ratio: float = 0.20,
        math_ratio: float = 0.20,
    ) -> List[Problem]:
        """Assembles the balanced 4-pillar mixture, using config weights if defined."""
        if self.config:
            pillars_cfg = self.config.get("pillars", {})
            tools_ratio = float(pillars_cfg.get("tools", {}).get("weight", tools_ratio))
            constraints_ratio = float(pillars_cfg.get("constraints", {}).get("weight", constraints_ratio))
            coding_ratio = float(pillars_cfg.get("coding", {}).get("weight", coding_ratio))
            math_ratio = float(pillars_cfg.get("mathematics", {}).get("weight", math_ratio))

        n_tools = int(total_count * tools_ratio)
        n_constraints = int(total_count * constraints_ratio)
        n_coding = int(total_count * coding_ratio)
        n_math = total_count - (n_tools + n_constraints + n_coding)

        print(f"  - Compiling {n_tools} Tool problems (target {tools_ratio*100:.0f}%)...")
        tool_probs = self.build_tool_problems(n_tools)

        print(f"  - Compiling {n_constraints} Constraint problems (target {constraints_ratio*100:.0f}%)...")
        cstr_probs = self.build_constraint_problems(n_constraints)

        print(f"  - Compiling {n_coding} Coding problems from MBPP (target {coding_ratio*100:.0f}%)...")
        code_probs = self.build_coding_problems(n_coding)

        print(f"  - Compiling {n_math} Mathematics problems from GSM8K (target {math_ratio*100:.0f}%)...")
        math_probs = self.build_math_problems(n_math)

        combined = tool_probs + cstr_probs + code_probs + math_probs
        self.rng.shuffle(combined)
        return combined


def main():
    parser = argparse.ArgumentParser(description="Compile Stage 4 Verifiable RL Dataset")
    parser.add_argument("--config", type=str, default="config/yaml/rl/rl_data.yaml", help="Path to YAML configuration")
    parser.add_argument("--target", type=int, default=None, help="Override total target number of problems")
    parser.add_argument("--output_dir", type=str, default=None, help="Override directory to save datasets")
    parser.add_argument("--val_ratio", type=float, default=None, help="Override fraction for validation split")
    parser.add_argument("--test_ratio", type=float, default=None, help="Override fraction for test split")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed for reproducibility")
    args = parser.parse_args()

    cfg: Dict[str, Any] = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    target = args.target or cfg.get("target_examples", 1000)
    output_dir = args.output_dir or cfg.get("output_dir", "output/rl")
    val_ratio = args.val_ratio if args.val_ratio is not None else cfg.get("val_ratio", 0.10)
    test_ratio = args.test_ratio if args.test_ratio is not None else cfg.get("test_ratio", 0.05)
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)

    builder = RLDatasetBuilder(seed=seed, config=cfg)
    print(f"🚀 Compiling {target} verifiable RL problems using config: {args.config}...")
    all_problems = builder.compile_mixture(total_count=target)

    n_val = int(len(all_problems) * val_ratio)
    n_test = int(len(all_problems) * test_ratio)
    n_train = len(all_problems) - n_val - n_test

    train_set = all_problems[:n_train]
    val_set = all_problems[n_train : n_train + n_val]
    test_set = all_problems[n_train + n_val :]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl([p.to_dict() for p in train_set], str(out_dir / "train_problems.jsonl"))
    write_jsonl([p.to_dict() for p in val_set], str(out_dir / "val_problems.jsonl"))
    write_jsonl([p.to_dict() for p in test_set], str(out_dir / "test_problems.jsonl"))

    print(f"\n✨ Successfully compiled verifiable RL dataset:")
    print(f"  - Output Dir: {out_dir}")
    print(f"  - Train:      {len(train_set)} problems -> {out_dir / 'train_problems.jsonl'}")
    print(f"  - Val:        {len(val_set)} problems -> {out_dir / 'val_problems.jsonl'}")
    print(f"  - Test:       {len(test_set)} problems -> {out_dir / 'test_problems.jsonl'}")


if __name__ == "__main__":
    main()
