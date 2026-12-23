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
DEFAULT_IFEVAL_URL = "https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/data/input_data.jsonl"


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
    if os.path.isdir(path):
        # Round-robin load all top-level domain *.jsonl files (excluding quarantine)
        domain_paths = sorted(
            os.path.join(path, fn)
            for fn in os.listdir(path)
            if fn.endswith(".jsonl") and not fn.startswith("quarantine")
        )
        per_domain = [load_jsonl(p) for p in domain_paths]
        records: List[Dict[str, Any]] = []
        max_len = max((len(lst) for lst in per_domain), default=0)
        for i in range(max_len):
            for lst in per_domain:
                if i < len(lst):
                    records.append(lst[i])
        return records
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

        # 2. Constraints config (Google IFEval)
        self.constraints_url = pillars_cfg.get("constraints", {}).get("source_url", DEFAULT_IFEVAL_URL)
        self.constraints_path = pillars_cfg.get("constraints", {}).get(
            "cache_path", os.path.join(cache_dir, "ifeval.jsonl")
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
        """Converts anneal tool trajectories into verifiable RL tool problems using stratified scenario balancing."""
        raw_records = load_jsonl(self.tools_path)
        if not raw_records:
            return []

        # 1. Group valid records by scenario_type
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for rec in raw_records:
            turns = rec.get("turns", [])
            if len(turns) < 2:
                continue

            user_prompt = turns[0].get("content", "").strip()
            asst_resp = turns[1].get("content", "").strip()
            if not user_prompt:
                continue

            call_policy = rec.get("call_policy", "required").lower()
            if call_policy in ("forbidden", "prohibited"):
                call_policy = "prohibited"

            scenario_type = rec.get("scenario_type", "single_call")

            # Extract ground-truth calls from assistant response
            extracted = self.tool_verifier.extract_tool_calls(asst_resp)
            expected_calls = []
            for c in extracted:
                if c.name and c.arguments is not None:
                    expected_calls.append({"name": c.name, "arguments": c.arguments})

            if call_policy == "required" and not expected_calls:
                continue

            rec_clean = dict(rec)
            rec_clean["_clean_user_prompt"] = user_prompt
            rec_clean["_clean_asst_resp"] = asst_resp
            rec_clean["_clean_call_policy"] = call_policy
            rec_clean["_clean_expected_calls"] = expected_calls
            rec_clean["_clean_scenario_type"] = scenario_type

            buckets.setdefault(scenario_type, []).append(rec_clean)

        # 2. Shuffle each bucket independently
        for b in buckets.values():
            self.rng.shuffle(b)

        # 3. Stratified round-robin selection across all scenarios with prompt deduplication
        problems: List[Problem] = []
        scenario_keys = sorted(list(buckets.keys()))
        indices = {k: 0 for k in scenario_keys}
        seen_prompts: set = set()

        while len(problems) < target_count and any(indices[k] < len(buckets[k]) for k in scenario_keys):
            for k in scenario_keys:
                if len(problems) >= target_count:
                    break
                while indices[k] < len(buckets[k]):
                    rec = buckets[k][indices[k]]
                    indices[k] += 1

                    user_prompt = rec["_clean_user_prompt"]
                    norm_prompt = user_prompt.strip().lower()
                    if norm_prompt in seen_prompts:
                        continue
                    seen_prompts.add(norm_prompt)

                    asst_resp = rec["_clean_asst_resp"]
                    call_policy = rec["_clean_call_policy"]
                    expected_calls = rec["_clean_expected_calls"]
                    scenario_type = rec["_clean_scenario_type"]
                    available_tools = rec.get("available_tools", [])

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
                    break

        self.rng.shuffle(problems)
        return problems

    def build_constraint_problems(self, target_count: int) -> List[Problem]:
        """Pulls and parses Google Research IFEval multi-constraint problems with deterministic verifier rules."""
        if not os.path.exists(self.constraints_path):
            try:
                download_if_needed(self.constraints_url, self.constraints_path)
            except Exception as e:
                print(f"⚠️ Unable to download IFEval: {e}")

        raw_records = load_jsonl(self.constraints_path)
        if not raw_records:
            return []

        self.rng.shuffle(raw_records)
        problems: List[Problem] = []
        seen_prompts: set = set()

        for rec in raw_records:
            if len(problems) >= target_count:
                break
            prompt_text = rec.get("prompt", "").strip()
            norm_prompt = prompt_text.lower()
            if not prompt_text or norm_prompt in seen_prompts:
                continue
            seen_prompts.add(norm_prompt)

            instr_ids = rec.get("instruction_id_list", [])
            kwargs_list = rec.get("kwargs", [])
            key = rec.get("key", len(problems))
            if not instr_ids:
                continue

            verifier_config: Dict[str, Any] = {}
            for instr, kwargs in zip(instr_ids, kwargs_list):
                if not isinstance(kwargs, dict):
                    kwargs = {}
                if instr == "keywords:forbidden_words":
                    forbidden = kwargs.get("forbidden_words", [])
                    if forbidden:
                        verifier_config.setdefault("negative_constraints", []).extend(forbidden)
                elif instr == "punctuation:no_comma":
                    verifier_config.setdefault("negative_constraints", []).append(",")
                elif instr == "keywords:existence":
                    kws = kwargs.get("keywords", [])
                    if kws:
                        verifier_config.setdefault("required_phrases", []).extend(kws)
                elif instr == "detectable_format:number_bullet_lists":
                    num_bullets = kwargs.get("num_bullets")
                    if num_bullets is not None:
                        verifier_config["exact_bullet_points"] = num_bullets
                elif instr == "length_constraints:number_words":
                    rel = kwargs.get("relation", "")
                    nw = kwargs.get("num_words")
                    if nw is not None:
                        if "at least" in rel:
                            verifier_config["min_words"] = nw
                        elif "at most" in rel or "less than" in rel:
                            verifier_config["max_words"] = nw
                elif instr == "detectable_format:json_format":
                    verifier_config["format"] = "json"
                elif instr == "detectable_content:postscript":
                    postscript_marker = kwargs.get("postscript_marker", "P.S.")
                    verifier_config.setdefault("required_phrases", []).append(postscript_marker)
                elif instr == "change_case:english_lowercase":
                    verifier_config["casing"] = "lowercase"
                elif instr == "change_case:english_capital":
                    verifier_config["casing"] = "uppercase"

            if not verifier_config:
                verifier_config["min_words"] = 5

            # Assign difficulty level based on count of active instructions
            level = 1 if len(instr_ids) == 1 else (3 if len(instr_ids) >= 3 else 2)

            prob = Problem(
                id=f"rl_ifeval_{key}",
                domain=Domain.CONSTRAINTS.value,
                prompt=prompt_text,
                level=level,
                metadata={"key": key, "instruction_id_list": instr_ids, "kwargs": kwargs_list},
                verifier_config=verifier_config,
            )
            problems.append(prob)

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
        seen_prompts: set = set()

        for rec in raw_records:
            if len(problems) >= target_count:
                break
            prompt_text = rec.get("text", "").strip()
            norm_prompt = prompt_text.lower()
            test_list = rec.get("test_list", [])
            if not prompt_text or not test_list or norm_prompt in seen_prompts:
                continue
            seen_prompts.add(norm_prompt)

            test_code = "\n".join(test_list)
            task_id = rec.get("task_id", len(problems))

            prob = Problem(
                id=f"rl_mbpp_{task_id}",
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
        seen_prompts: set = set()

        for idx, rec in enumerate(raw_records):
            if len(problems) >= target_count:
                break
            question = rec.get("question", "").strip()
            norm_prompt = question.lower()
            answer_full = rec.get("answer", "").strip()
            if not question or not answer_full or norm_prompt in seen_prompts:
                continue
            seen_prompts.add(norm_prompt)

            # GSM8K ground truth ends with #### <number>
            match = re.search(r"####\s*(-?[0-9,]+(?:\.[0-9]+)?)", answer_full)
            if not match:
                continue

            ground_truth = match.group(1).replace(",", "").strip()

            prob = Problem(
                id=f"rl_gsm8k_{idx}",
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

        return problems

    def compile_mixture(
        self,
        total_count: int = 1000,
        tools_ratio: float = 0.35,
        constraints_ratio: float = 0.25,
        coding_ratio: float = 0.20,
        math_ratio: float = 0.20,
    ) -> List[Problem]:
        """Assembles the balanced 4-pillar mixture with guaranteed zero prompt repetition."""
        if self.config:
            pillars_cfg = self.config.get("pillars", {})
            tools_ratio = float(pillars_cfg.get("tools", {}).get("weight", tools_ratio))
            constraints_ratio = float(pillars_cfg.get("constraints", {}).get("weight", constraints_ratio))
            coding_ratio = float(pillars_cfg.get("coding", {}).get("weight", coding_ratio))
            math_ratio = float(pillars_cfg.get("mathematics", {}).get("weight", math_ratio))

        n_tools = int(total_count * tools_ratio)
        n_constraints = int(total_count * constraints_ratio)
        n_coding = int(total_count * coding_ratio)

        print(f"  - Compiling {n_tools} Tool problems (target {tools_ratio*100:.0f}%)...")
        tool_probs = self.build_tool_problems(n_tools)

        print(f"  - Compiling {n_constraints} Constraint problems (target {constraints_ratio*100:.0f}%)...")
        cstr_probs = self.build_constraint_problems(n_constraints)

        print(f"  - Compiling {n_coding} Coding problems from MBPP (target {coding_ratio*100:.0f}%)...")
        code_probs = self.build_coding_problems(n_coding)

        # Allocate remainder dynamically to Math (GSM8K has >7000 unique questions)
        n_math = total_count - (len(tool_probs) + len(cstr_probs) + len(code_probs))
        print(f"  - Compiling {n_math} Mathematics problems from GSM8K (natural balance)...")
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

    # Stratified or prompt-disjoint splitting
    n_val = int(len(all_problems) * val_ratio)
    n_test = int(len(all_problems) * test_ratio)
    n_train = len(all_problems) - n_val - n_test

    train_set = all_problems[:n_train]
    val_set = all_problems[n_train : n_train + n_val]
    test_set = all_problems[n_train + n_val :]

    # Assert 0 prompt overlap between splits
    train_prompts = set(p.prompt.strip().lower() for p in train_set)
    val_prompts = set(p.prompt.strip().lower() for p in val_set)
    test_prompts = set(p.prompt.strip().lower() for p in test_set)

    leak_tv = len(train_prompts.intersection(val_prompts))
    leak_tt = len(train_prompts.intersection(test_prompts))
    leak_vt = len(val_prompts.intersection(test_prompts))

    if leak_tv > 0 or leak_tt > 0 or leak_vt > 0:
        raise ValueError(
            f"❌ Benchmark isolation failed! Data leakage detected: "
            f"Train-Val: {leak_tv}, Train-Test: {leak_tt}, Val-Test: {leak_vt}"
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl([p.to_dict() for p in train_set], str(out_dir / "train_problems.jsonl"))
    write_jsonl([p.to_dict() for p in val_set], str(out_dir / "val_problems.jsonl"))
    write_jsonl([p.to_dict() for p in test_set], str(out_dir / "test_problems.jsonl"))

    print(f"\n✨ Successfully compiled verifiable RL dataset:")
    print(f"  - Output Dir:            {out_dir}")
    print(f"  - Train:                 {len(train_set)} problems -> {out_dir / 'train_problems.jsonl'}")
    print(f"  - Val:                   {len(val_set)} problems -> {out_dir / 'val_problems.jsonl'}")
    print(f"  - Test:                  {len(test_set)} problems -> {out_dir / 'test_problems.jsonl'}")
    print(f"  - Train/Val/Test Leak:   0 prompts (100% disjoint benchmark isolation verified)")


if __name__ == "__main__":
    main()
