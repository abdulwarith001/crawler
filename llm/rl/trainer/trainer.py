"""
Stage 4: Verifiable Reasoning Reinforcement Learning Trainer.
Manages problem rollouts, verifier feedback loops, RL policy optimization, and experiment tracking.
"""

from collections import defaultdict
import copy
from datetime import datetime, timezone
import json
import os
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from llm.gpt.model import GPTModel
from llm.tokenizer.tokenizer import Tokenizer
from llm.trainer.distributed import (
    is_distributed,
    get_rank,
    get_world_size,
    is_rank_0,
    barrier,
)

from ..problems.base import Problem
from ..problems.dataset import RLProblemDataset
from ..problems.curriculum import CurriculumScheduler
from ..problems.sampler import ProblemSampler
from ..verifiers.base import Verifier
from ..verifiers.coding import CodingVerifier
from ..verifiers.math import MathVerifier
from ..verifiers.algorithms import AlgorithmVerifier
from ..verifiers.tools import ToolCallingVerifier
from ..verifiers.constraints import ConstraintVerifier
from ..verifiers.reward import RewardEngine, RewardConfig
from ..policy.policy_wrapper import VerifiableRLPolicy
from ..trajectory.trajectory import Trajectory, StepAttempt, RetryController
from ..algorithms.base import RLAlgorithm
from ..algorithms.reinforce import REINFORCEAlgorithm
from ..algorithms.ppo import PPOAlgorithm
from ..algorithms.grpo import GRPOAlgorithm
from ..algorithms.kl import SampledKLEstimator
from ..algorithms.loss import VRRLLoss
from ..replay.buffer import ExperienceBuffer
from .diagnostics import GradientDiagnostics
from .manifest import VRRLManifestGenerator


class VerifiableRLTrainer:
    """
    Core trainer for Stage 4 Verifiable Reasoning RL.
    """

    def __init__(
        self,
        config: Any,
        policy_model: GPTModel,
        tokenizer: Tokenizer,
        train_dataset: RLProblemDataset,
        eval_dataset: Optional[RLProblemDataset] = None,
        reference_model: Optional[GPTModel] = None,
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[_LRScheduler] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config if not isinstance(config, dict) else SimpleNamespace(**config)
        self.device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset

        # 1. Models
        self.policy_model = policy_model.to(self.device)
        self.policy_model.train()

        self.reference_model = None
        if reference_model is not None:
            self.reference_model = reference_model.to(self.device)
            self.reference_model.eval()
            for p in self.reference_model.parameters():
                p.requires_grad = False

        # 2. Policy Wrapper
        train_cfg = getattr(self.config, "training", {})
        rl_cfg = getattr(self.config, "rl", {})
        if isinstance(train_cfg, dict):
            train_cfg = SimpleNamespace(**train_cfg)
        if isinstance(rl_cfg, dict):
            rl_cfg = SimpleNamespace(**rl_cfg)

        self.policy = VerifiableRLPolicy(
            model=self.policy_model,
            tokenizer=self.tokenizer,
            train_reasoning=getattr(rl_cfg, "train_reasoning", True),
            train_solution=getattr(rl_cfg, "train_solution", True),
            device=self.device,
        )

        # 3. Verifiers Map
        sandbox_cfg = getattr(self.config, "sandbox", {})
        if isinstance(sandbox_cfg, dict):
            sandbox_cfg = SimpleNamespace(**sandbox_cfg)

        timeout = getattr(sandbox_cfg, "timeout_seconds", 3.0)
        mem_mb = getattr(sandbox_cfg, "memory_limit_mb", 512)
        net_on = getattr(sandbox_cfg, "network_enabled", False)

        self.verifiers: Dict[str, Verifier] = {
            "mathematics": MathVerifier(),
            "coding": CodingVerifier(timeout_seconds=timeout, memory_limit_mb=mem_mb, network_enabled=net_on),
            "algorithms": AlgorithmVerifier(timeout_seconds=timeout, memory_limit_mb=mem_mb),
            "tools": ToolCallingVerifier(),
            "constraints": ConstraintVerifier(thought_stripping=True),
            "chat": ConstraintVerifier(thought_stripping=True),
        }

        # 4. Reward Engine
        rew_cfg = getattr(self.config, "reward", {})
        if isinstance(rew_cfg, dict):
            rew_cfg = SimpleNamespace(**rew_cfg)
        reward_config = RewardConfig(
            mode=getattr(rew_cfg, "mode", "partial"),
            success_reward=getattr(rew_cfg, "success_reward", 1.0),
            failure_reward=getattr(rew_cfg, "failure_reward", 0.0),
            timeout_penalty=getattr(rew_cfg, "timeout_penalty", -0.2),
            credit_assignment_mode=getattr(rew_cfg, "credit_assignment_mode", "episode"),
        )
        self.reward_engine = RewardEngine(reward_config)

        # 5. Retry Controller
        attempts_cfg = getattr(self.config, "attempts", {})
        if isinstance(attempts_cfg, dict):
            attempts_cfg = SimpleNamespace(**attempts_cfg)

        gen_cfg = getattr(self.config, "generation", {})
        if isinstance(gen_cfg, dict):
            gen_cfg = SimpleNamespace(**gen_cfg)

        self.retry_controller = RetryController(
            max_attempts=getattr(attempts_cfg, "max_attempts", 3),
            feedback_enabled=getattr(attempts_cfg, "feedback_enabled", True),
            reward_engine=self.reward_engine,
            max_new_tokens=getattr(gen_cfg, "max_new_tokens", 512),
            temperature=getattr(gen_cfg, "temperature", 0.7),
            top_p=getattr(gen_cfg, "top_p", 0.95),
        )

        # 6. Curriculum & Sampler
        curr_cfg = getattr(self.config, "curriculum", {})
        if isinstance(curr_cfg, dict):
            curr_cfg = SimpleNamespace(**curr_cfg)
        self.curriculum = None
        if getattr(curr_cfg, "enabled", True):
            self.curriculum = CurriculumScheduler(
                strategy=getattr(curr_cfg, "strategy", "adaptive"),
                current_level=getattr(curr_cfg, "initial_level", 1),
                max_level=getattr(curr_cfg, "max_level", 3),
                success_threshold=getattr(curr_cfg, "success_threshold", 0.75),
            )

        samp_cfg = getattr(self.config, "sampling", {})
        if isinstance(samp_cfg, dict):
            samp_cfg = SimpleNamespace(**samp_cfg)
        self.sampler = ProblemSampler(
            dataset=self.train_dataset,
            strategy=getattr(samp_cfg, "strategy", "domain_balanced"),
            curriculum=self.curriculum,
            seed=getattr(train_cfg, "seed", 42),
        )

        # 7. RL Algorithm & Loss
        algo_name = getattr(rl_cfg, "algorithm", "reinforce").lower()
        if algo_name == "grpo":
            self.algorithm: RLAlgorithm = GRPOAlgorithm(
                group_size=getattr(rl_cfg, "group_size", 4),
                clip_range=getattr(rl_cfg, "clip_range", 0.2),
                kl_weight=getattr(rl_cfg, "kl_weight", 0.04),
                entropy_coef=getattr(rl_cfg, "entropy_coef", 0.001),
            )
        elif algo_name == "ppo":
            self.algorithm: RLAlgorithm = PPOAlgorithm(
                clip_range=getattr(rl_cfg, "clip_range", 0.2),
                entropy_coef=getattr(rl_cfg, "entropy_coef", 0.01),
            )
        else:
            self.algorithm = REINFORCEAlgorithm(
                entropy_coef=getattr(rl_cfg, "entropy_coef", 0.01),
            )


        self.kl_estimator = SampledKLEstimator(reference_model=self.reference_model)

        ret_cfg = getattr(self.config, "retention", {})
        if isinstance(ret_cfg, dict):
            ret_cfg = SimpleNamespace(**ret_cfg)

        # Prevent double-counting KL if GRPO already regularizes token-level KL
        ret_kl_weight = getattr(ret_cfg, "kl_weight", 0.02) if getattr(ret_cfg, "enabled", True) else 0.0
        if algo_name == "grpo" and getattr(self.algorithm, "kl_weight", 0.0) > 0.0:
            ret_kl_weight = 0.0

        self.loss_engine = VRRLLoss(
            algorithm=self.algorithm,
            kl_estimator=self.kl_estimator,
            kl_weight=ret_kl_weight,
            lm_weight=getattr(ret_cfg, "lm_weight", 0.05) if getattr(ret_cfg, "enabled", True) else 0.0,
        )

        # 8. Replay Buffer
        rep_cfg = getattr(self.config, "replay", {})
        if isinstance(rep_cfg, dict):
            rep_cfg = SimpleNamespace(**rep_cfg)
        self.replay_buffer = None
        if getattr(rep_cfg, "enabled", False):
            self.replay_buffer = ExperienceBuffer(
                capacity=getattr(rep_cfg, "capacity", 10000),
                seed=getattr(train_cfg, "seed", 42),
            )

        # 9. Optimizer & Scheduler
        lr = float(getattr(train_cfg, "learning_rate", 1e-6))
        self.optimizer = optimizer or torch.optim.AdamW(self.policy_model.parameters(), lr=lr, weight_decay=0.01)
        self.scheduler = scheduler

        # 10. Run Directory & Checkpoint Directory Tracking
        base_out_dir = getattr(self.config, "output_dir", "runs/rl")
        self.run_id = getattr(self.config, "run_id", f"vrrl_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        self.output_dir = os.path.join(base_out_dir, self.run_id)
        self.checkpoint_dir = getattr(self.config, "checkpoint_dir", "checkpoints/rl")

        if is_rank_0():
            os.makedirs(self.output_dir, exist_ok=True)
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            os.makedirs(os.path.join(self.output_dir, "evaluations"), exist_ok=True)

        self.global_step = 0
        self.episode_count = 0
        self.best_reward = -float("inf")
        self.metrics_history: List[Dict[str, Any]] = []

    def get_verifier(self, domain: str) -> Verifier:
        return self.verifiers.get(domain.lower(), self.verifiers["coding"])

    def train_step(self, trajectories: List[Trajectory]) -> Dict[str, float]:
        """
        Performs differentiable forward pass, computes VRRL loss, backpropagates, and updates policy parameters.
        """
        self.policy_model.train()
        self.optimizer.zero_grad()

        all_input_ids: List[torch.Tensor] = []
        all_action_masks: List[torch.Tensor] = []
        all_rewards: List[float] = []

        for traj in trajectories:
            for attempt in traj.attempts:
                if not attempt.full_tokens or sum(attempt.action_mask) == 0:
                    continue
                all_input_ids.append(torch.tensor(attempt.full_tokens, dtype=torch.long, device=self.device))
                all_action_masks.append(torch.tensor(attempt.action_mask, dtype=torch.float32, device=self.device))
                all_rewards.append(attempt.reward)

        if not all_input_ids:
            return {"loss": 0.0, "reward": 0.0}

        # Pad sequences to batch max length
        max_len = max(t.size(0) for t in all_input_ids)
        batch_input_ids = torch.zeros((len(all_input_ids), max_len), dtype=torch.long, device=self.device)
        batch_action_mask = torch.zeros((len(all_action_masks), max_len), dtype=torch.float32, device=self.device)

        for i, (inp, mask) in enumerate(zip(all_input_ids, all_action_masks)):
            batch_input_ids[i, :inp.size(0)] = inp
            batch_action_mask[i, :mask.size(0)] = mask

        batch_rewards = torch.tensor(all_rewards, dtype=torch.float32, device=self.device)

        # Snapshot parameters on CPU before update for diagnostic delta verification (saves ~1.5GB VRAM)
        old_params = {name: p.detach().cpu() for name, p in self.policy_model.named_parameters() if p.requires_grad}

        # Differentiable forward pass for action logprobs & entropy with mixed-precision autocast
        device_type = "cuda" if torch.cuda.is_available() and self.device.type == "cuda" else "cpu"
        mp_cfg = getattr(self.config.training, "mixed_precision", "bf16") if hasattr(self.config, "training") else "bf16"
        autocast_enabled = (device_type == "cuda") and (mp_cfg in ["bf16", "fp16"])
        autocast_dtype = torch.bfloat16 if mp_cfg == "bf16" else torch.float16

        with torch.autocast(device_type=device_type, dtype=autocast_dtype, enabled=autocast_enabled):
            token_logprobs, summed_logprobs, entropy = self.policy.compute_logprobs_and_entropy(
                input_ids=batch_input_ids,
                action_mask=batch_action_mask,
            )

            # Unified VRRL Loss (Policy Gradient + KL + LM retention)
            loss_output = self.loss_engine(
                summed_logprobs=summed_logprobs,
                rewards=batch_rewards,
                entropy=entropy,
                token_logprobs=token_logprobs,
                input_ids=batch_input_ids,
                action_mask=batch_action_mask,
                policy_model=self.policy_model,
            )
            loss = loss_output.total_loss

        loss.backward()

        # Gradient Diagnostics
        grad_diag = GradientDiagnostics.check_gradients(self.policy_model)

        # Gradient Clipping
        train_cfg = getattr(self.config, "training", {})
        max_grad_norm = float(getattr(train_cfg, "max_grad_norm", 1.0))
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), max_grad_norm)

        self.optimizer.step()
        if self.scheduler:
            self.scheduler.step()

        # Compute parameter update delta
        update_diag = GradientDiagnostics.compute_param_update_norm(old_params, self.policy_model)

        metrics = dict(loss_output.metrics)
        metrics.update(grad_diag)
        metrics.update(update_diag)
        metrics["learning_rate"] = self.optimizer.param_groups[0]["lr"]

        return metrics

    def evaluate_validation(self, max_problems: int = 20) -> Dict[str, float]:
        """Evaluates model performance across held-out validation problems."""
        if not self.eval_dataset or len(self.eval_dataset) == 0:
            return {}

        self.policy_model.eval()
        success_first = 0
        success_eventual = 0
        eval_probs = self.eval_dataset.problems[:max_problems]

        with torch.no_grad():
            for prob in eval_probs:
                v = self.get_verifier(prob.domain)
                traj = self.retry_controller.solve_problem(
                    problem=prob,
                    policy=self.policy,
                    verifier=v,
                    model_version=f"eval_step_{self.global_step}",
                )
                if traj.attempts and traj.attempts[0].verifier_result.passed:
                    success_first += 1
                if traj.success:
                    success_eventual += 1

        self.policy_model.train()
        n = max(1, len(eval_probs))
        return {
            "val_pass_at_1": success_first / n,
            "val_pass_eventual": success_eventual / n,
            "val_num_evaluated": len(eval_probs),
        }

    def train(self, max_steps: Optional[int] = None) -> Dict[str, Any]:
        """
        Main VRRL training loop.
        """
        train_cfg = getattr(self.config, "training", {})
        total_steps = max_steps or int(getattr(train_cfg, "max_steps", 100))
        update_mode = getattr(train_cfg, "update_mode", "online").lower()
        batch_size = int(getattr(train_cfg, "batch_size", 1))

        if is_rank_0():
            print("=" * 80)
            print("🚀 STAGE 4: VERIFIABLE REASONING REINFORCEMENT LEARNING (VRRL)")
            print(f"  Run ID           : {self.run_id}")
            print(f"  Max Steps        : {total_steps}")
            print(f"  Update Mode      : {update_mode} (batch_size={batch_size})")
            print(f"  Algorithm        : {self.loss_engine.algorithm.__class__.__name__}")
            print(f"  Training Problems: {len(self.train_dataset)}")
            print("=" * 80)

            # Write manifest
            manifest = VRRLManifestGenerator.generate(
                run_id=self.run_id,
                config=self.config,
                checkpoint_path=getattr(self.config, "starting_checkpoint", None),
                dataset_path=getattr(self.config, "dataset_path", None),
            )
            with open(os.path.join(self.output_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)

            # Pre-RL Baseline Validation (Step 0)
            if self.eval_dataset:
                print("[VRRL] Evaluating Step 0 Pre-RL Baseline on Validation Set...")
                base_metrics = self.evaluate_validation(max_problems=20)
                print(
                    f"[VRRL Baseline Step 0000] Val Pass@1: {base_metrics.get('val_pass_at_1', 0.0)*100:.1f}% | "
                    f"Val Pass@End: {base_metrics.get('val_pass_eventual', 0.0)*100:.1f}%"
                )

        accumulated_trajectories: List[Trajectory] = []
        start_time = time.time()
        total_tokens_processed = 0

        first_attempt_successes = 0
        eventual_successes = 0
        total_episodes = 0
        total_attempts_made = 0

        while self.global_step < total_steps:
            problem = self.sampler.sample()
            verifier = self.get_verifier(problem.domain)

            # Collect problem rollout
            traj = self.retry_controller.solve_problem(
                problem=problem,
                policy=self.policy,
                verifier=verifier,
                model_version=f"step_{self.global_step}",
            )

            total_episodes += 1
            total_attempts_made += traj.num_attempts
            if traj.attempts and traj.attempts[0].verifier_result.passed:
                first_attempt_successes += 1
            if traj.success:
                eventual_successes += 1

            if self.curriculum:
                self.curriculum.record_outcome(traj.success, domain=problem.domain)

            if self.replay_buffer:
                self.replay_buffer.add(traj)

            accumulated_trajectories.append(traj)

            # Log episode JSONL
            if is_rank_0():
                with open(os.path.join(self.output_dir, "episodes.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(traj.to_dict()) + "\n")

            # Determine whether to update weights
            should_update = (update_mode == "online") or (len(accumulated_trajectories) >= batch_size)

            if should_update:
                step_start = time.time()
                step_metrics = self.train_step(accumulated_trajectories)
                step_duration = time.time() - step_start

                tokens_in_step = sum(
                    sum(len(a.full_tokens) for a in t.attempts) for t in accumulated_trajectories
                )
                total_tokens_processed += tokens_in_step
                self.global_step += 1

                eval_interval = int(getattr(train_cfg, "eval_interval", 50))
                if self.eval_dataset and (self.global_step % eval_interval == 0 or self.global_step == total_steps):
                    val_metrics = self.evaluate_validation(max_problems=20)
                    step_metrics.update(val_metrics)
                    if is_rank_0():
                        print(
                            f"[VRRL Val Step {self.global_step:04d}] "
                            f"Val Pass@1: {val_metrics.get('val_pass_at_1', 0.0)*100:.1f}% | "
                            f"Val Pass@End: {val_metrics.get('val_pass_eventual', 0.0)*100:.1f}%"
                        )

                step_metrics.update({
                    "step": self.global_step,
                    "episode": total_episodes,
                    "first_attempt_success_rate": first_attempt_successes / total_episodes,
                    "eventual_success_rate": eventual_successes / total_episodes,
                    "average_attempts": total_attempts_made / total_episodes,
                    "tokens_per_sec": tokens_in_step / max(1e-4, step_duration),
                    "total_tokens": total_tokens_processed,
                    "curriculum_level": self.curriculum.get_current_level() if self.curriculum else 1,
                })

                self.metrics_history.append(step_metrics)

                if is_rank_0():
                    with open(os.path.join(self.output_dir, "metrics.jsonl"), "a", encoding="utf-8") as f:
                        f.write(json.dumps(step_metrics) + "\n")

                    if self.global_step % max(1, int(getattr(train_cfg, "log_interval", 1))) == 0:
                        print(
                            f"[VRRL Step {self.global_step:04d}/{total_steps:04d}] "
                            f"Loss: {step_metrics.get('total_loss', 0.0):.4f} | "
                            f"Rew: {step_metrics.get('mean_reward', 0.0):.3f} | "
                            f"Succ@1: {step_metrics['first_attempt_success_rate']*100:.1f}% | "
                            f"Succ@End: {step_metrics['eventual_success_rate']*100:.1f}% | "
                            f"GradNorm: {step_metrics.get('grad_norm', 0.0):.3f} | "
                            f"UpdNorm: {step_metrics.get('param_update_norm', 0.0):.6f}"
                        )

                    # Save checkpoint
                    save_interval = int(getattr(train_cfg, "save_interval", 50))
                    if self.global_step % save_interval == 0 or self.global_step == total_steps:
                        self.save_checkpoint(f"checkpoint_step_{self.global_step}.pt")
                    
                    if getattr(train_cfg, "save_best", True):
                        reward = step_metrics.get("reward", 0.0)
                        if reward >= self.best_reward:
                            self.best_reward = reward
                            self.save_checkpoint("best.pt")

                # Reset accumulated trajectories for next step and release CUDA cache
                accumulated_trajectories.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if is_rank_0():
            self.save_checkpoint("latest.pt")
            self.save_checkpoint("final.pt")
            print("=" * 80)
            print("🎉 STAGE 4 VRRL TRAINING COMPLETED SUCCESSFULLY!")
            print(f"  Total Steps Completed : {self.global_step}")
            print(f"  Total Episodes        : {total_episodes}")
            print(f"  First-Attempt Success : {first_attempt_successes / max(1, total_episodes) * 100:.2f}%")
            print(f"  Eventual Success Rate : {eventual_successes / max(1, total_episodes) * 100:.2f}%")
            print("=" * 80)

        return {
            "global_step": self.global_step,
            "total_episodes": total_episodes,
            "first_attempt_success_rate": first_attempt_successes / max(1, total_episodes),
            "eventual_success_rate": eventual_successes / max(1, total_episodes),
            "total_tokens": total_tokens_processed,
        }

    def save_checkpoint(self, filename: str) -> str:
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        path = os.path.join(self.checkpoint_dir, filename)
        ckpt = {
            "global_step": self.global_step,
            "model_state_dict": self.policy_model.state_dict(),
            "model_config": getattr(self.policy_model, "model_config", None),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "curriculum_state": self.curriculum.state_dict() if self.curriculum else None,
            "replay_state": self.replay_buffer.state_dict() if self.replay_buffer else None,
            "config": self.config if isinstance(self.config, dict) else vars(self.config),
            "rng_state": torch.get_rng_state(),
        }
        torch.save(ckpt, path)
        return path

    def load_checkpoint(self, checkpoint_path: str) -> None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.global_step = ckpt.get("global_step", 0)
        self.policy_model.load_state_dict(ckpt["model_state_dict"])
        if self.optimizer and "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scheduler and ckpt.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if self.curriculum and ckpt.get("curriculum_state"):
            self.curriculum.load_state_dict(ckpt["curriculum_state"])
