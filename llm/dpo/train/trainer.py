"""
Stage 3: Direct Preference Optimization (DPO) Trainer Module.

Manages dual-model policy-reference forward execution, Bradley-Terry preference optimization,
implicit reward metrics, and capability retention validation.
"""

import copy
import json
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from llm.gpt.model import GPTModel
from llm.config.model_config import ModelConfig
from llm.dpo.loss.dpo_loss import DPOLoss
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.dpo.data.dataset import DPODataset
from llm.dpo.data.collate import DPODataCollator
from llm.dpo.train.manifest import DPOManifestGenerator
from llm.optimizer.adamw import GPTAdamW
from llm.scheduler.cosine_scheduler import WarmupCosineScheduler
from llm.trainer.checkpoint_manager import CheckpointManager
from llm.trainer.progress import EarlyStopping
from llm.trainer.distributed import (
    is_distributed,
    get_rank,
    get_world_size,
    is_rank_0,
    barrier,
    unwrap_model,
)


class DPOTrainer:
    """
    Direct Preference Optimization (DPO) Trainer for LLM alignment.
    """

    def __init__(
        self,
        config: Any,
        policy_model: GPTModel,
        reference_model: GPTModel,
        tokenizer: Any,
        train_dataset: DPODataset,
        eval_dataset: Optional[DPODataset] = None,
        capability_eval_dataset: Optional[Dataset] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config
        self.device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.capability_eval_dataset = capability_eval_dataset

        # 1. Policy Model (Trainable)
        self.policy_model = policy_model.to(self.device)
        self.policy_model.train()

        # 2. Reference Model (Frozen, strictly zero gradients)
        self.reference_model = reference_model.to(self.device)
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False

        # 3. Loss Engines
        self.beta = getattr(config, "beta", 0.1)
        self.dpo_loss_fn = DPOLoss(
            beta=self.beta,
            label_smoothing=getattr(config, "label_smoothing", 0.0),
            length_normalization=getattr(config, "length_normalization", False),
        )
        self.ce_loss_fn = GPTCrossEntropyLoss(ignore_index=-100)

        # 4. Distributed Setup
        self.world_size = get_world_size() if is_distributed() else 1
        self.rank = get_rank() if is_distributed() else 0

        if is_distributed():
            from torch.nn.parallel import DistributedDataParallel as DDP
            self.model_engine = DDP(self.policy_model, device_ids=[self.device.index] if self.device.type == "cuda" else None)
        else:
            self.model_engine = self.policy_model

        # 5. Optimizer & Scheduler
        self.learning_rate = getattr(config, "learning_rate", 5e-6)
        self.min_learning_rate = getattr(config, "min_learning_rate", 5e-7)
        self.weight_decay = getattr(config, "weight_decay", 0.01)
        self.warmup_steps = getattr(config, "warmup_steps", 100)
        self.epochs = getattr(config, "epochs", 1)
        self.max_steps = getattr(config, "max_steps", None)

        self.optimizer = GPTAdamW(
            model=self.policy_model,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        self.micro_batch_size = getattr(config, "micro_batch_size", getattr(config, "batch_size", 2))
        self.gradient_accumulation_steps = getattr(config, "gradient_accumulation_steps", 4)
        self.effective_global_batch = self.micro_batch_size * self.gradient_accumulation_steps * self.world_size
        setattr(self.config, "effective_global_batch", self.effective_global_batch)
        setattr(self.config, "world_size", self.world_size)

        steps_per_epoch = max(1, len(self.train_dataset) // (self.micro_batch_size * self.world_size * self.gradient_accumulation_steps))
        total_training_steps = steps_per_epoch * self.epochs
        if self.max_steps is not None and self.max_steps > 0:
            self.total_steps = min(total_training_steps, self.max_steps)
        else:
            self.total_steps = total_training_steps

        effective_warmup = min(self.warmup_steps, max(1, self.total_steps - 1)) if self.total_steps > 1 else 0

        self.scheduler = WarmupCosineScheduler(
            optimizer=self.optimizer,
            max_learning_rate=self.learning_rate,
            min_learning_rate=self.min_learning_rate,
            warmup_steps=effective_warmup,
            total_training_steps=self.total_steps,
        )

        # 6. Data Loaders
        self.pad_token_id = getattr(self.tokenizer, "pad_token_id", 0)
        self.collator = DPODataCollator(
            pad_token_id=self.pad_token_id,
            max_seq_len=getattr(config, "context_length", 2048),
        )

        train_sampler = DistributedSampler(self.train_dataset, shuffle=True) if is_distributed() else None
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.micro_batch_size,
            sampler=train_sampler,
            shuffle=(train_sampler is None),
            collate_fn=self.collator,
            drop_last=True,
        )

        self.eval_loader = None
        if self.eval_dataset is not None:
            eval_sampler = DistributedSampler(self.eval_dataset, shuffle=False) if is_distributed() else None
            self.eval_loader = DataLoader(
                self.eval_dataset,
                batch_size=self.micro_batch_size,
                sampler=eval_sampler,
                shuffle=False,
                collate_fn=self.collator,
            )

        # 7. Output directory & checkpointing
        self.output_dir = getattr(config, "output_dir", "checkpoints/dpo")
        if is_rank_0():
            os.makedirs(self.output_dir, exist_ok=True)

        self.checkpoint_manager = CheckpointManager(
            self.output_dir,
            max_to_keep=getattr(config, "max_checkpoints_to_keep", 3),
        )
        self.early_stopping = EarlyStopping(
            patience=getattr(config, "early_stopping_patience", 3),
            min_delta=getattr(config, "early_stopping_min_delta", 0.001),
        )
        self.manifest_generator = DPOManifestGenerator(output_dir=self.output_dir)

        # 8. Mixed precision
        self.mixed_precision = getattr(config, "mixed_precision", "bf16").lower()
        self.use_amp = self.device.type == "cuda" and self.mixed_precision in ["bf16", "fp16"]
        self.amp_dtype = torch.bfloat16 if self.mixed_precision == "bf16" else torch.float16
        
        if hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=(self.use_amp and self.mixed_precision == "fp16"))
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=(self.use_amp and self.mixed_precision == "fp16"))

        # State tracking
        self.global_step = 0
        self.best_eval_loss = float("inf")
        self.training_start_time = None

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        accum_step: int,
    ) -> Tuple[float, Dict[str, float], bool]:
        chosen_input_ids = batch["chosen_input_ids"].to(self.device)
        chosen_labels = batch["chosen_labels"].to(self.device)
        rejected_input_ids = batch["rejected_input_ids"].to(self.device)
        rejected_labels = batch["rejected_labels"].to(self.device)

        batch_size = chosen_input_ids.shape[0]

        concatenated_inputs = torch.cat([chosen_input_ids, rejected_input_ids], dim=0)
        concatenated_labels = torch.cat([chosen_labels, rejected_labels], dim=0)

        # 1. Policy Model Forward Pass
        autocast_ctx = torch.amp.autocast(self.device.type, enabled=self.use_amp, dtype=self.amp_dtype) if hasattr(torch.amp, "autocast") else torch.cuda.amp.autocast(enabled=self.use_amp, dtype=self.amp_dtype)
        with autocast_ctx:
            policy_logits = self.model_engine(concatenated_inputs)
            policy_logps = DPOLoss.get_batch_logps(
                policy_logits,
                concatenated_labels,
                length_normalization=self.dpo_loss_fn.length_normalization,
            )
            policy_chosen_logps = policy_logps[:batch_size]
            policy_rejected_logps = policy_logps[batch_size:]

        # 2. Reference Model Forward Pass (Zero Gradients)
        with torch.no_grad():
            with autocast_ctx:
                ref_logits = self.reference_model(concatenated_inputs)
                ref_logps = DPOLoss.get_batch_logps(
                    ref_logits,
                    concatenated_labels,
                    length_normalization=self.dpo_loss_fn.length_normalization,
                )
                ref_chosen_logps = ref_logps[:batch_size]
                ref_rejected_logps = ref_logps[batch_size:]

        # 3. Compute DPO Loss & Metrics
        loss, step_metrics = self.dpo_loss_fn(
            policy_chosen_logps=policy_chosen_logps,
            policy_rejected_logps=policy_rejected_logps,
            reference_chosen_logps=ref_chosen_logps,
            reference_rejected_logps=ref_rejected_logps,
        )

        scaled_loss = loss / self.gradient_accumulation_steps

        # 4. Backward Pass
        if self.scaler.is_enabled():
            self.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        did_step = False
        if (accum_step + 1) % self.gradient_accumulation_steps == 0:
            if self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), getattr(self.config, "gradient_clipping", 1.0))
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), getattr(self.config, "gradient_clipping", 1.0))
                self.optimizer.step()

            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            did_step = True

        metrics_float = {k: v.item() if isinstance(v, torch.Tensor) else float(v) for k, v in step_metrics.items()}
        return loss.item(), metrics_float, did_step

    def evaluate(self) -> Dict[str, float]:
        if self.eval_loader is None:
            return {}

        self.policy_model.eval()
        total_loss = 0.0
        total_acc = 0.0
        total_margin = 0.0
        total_chosen_reward = 0.0
        total_rejected_reward = 0.0
        num_batches = 0

        max_eval_batches = getattr(self.config, "max_eval_batches", 100)
        with torch.no_grad():
            for i, batch in enumerate(self.eval_loader):
                if max_eval_batches is not None and i >= max_eval_batches:
                    break
                chosen_input_ids = batch["chosen_input_ids"].to(self.device)
                chosen_labels = batch["chosen_labels"].to(self.device)
                rejected_input_ids = batch["rejected_input_ids"].to(self.device)
                rejected_labels = batch["rejected_labels"].to(self.device)
                batch_size = chosen_input_ids.shape[0]

                concatenated_inputs = torch.cat([chosen_input_ids, rejected_input_ids], dim=0)
                concatenated_labels = torch.cat([chosen_labels, rejected_labels], dim=0)

                autocast_eval = (
                    torch.amp.autocast(self.device.type, enabled=self.use_amp, dtype=self.amp_dtype)
                    if hasattr(torch.amp, "autocast") and hasattr(self.device, "type")
                    else torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype)
                )
                with autocast_eval:
                    policy_logits = self.policy_model(concatenated_inputs)
                    policy_logps = DPOLoss.get_batch_logps(policy_logits, concatenated_labels)
                    policy_chosen_logps = policy_logps[:batch_size]
                    policy_rejected_logps = policy_logps[batch_size:]

                    ref_logits = self.reference_model(concatenated_inputs)
                    ref_logps = DPOLoss.get_batch_logps(ref_logits, concatenated_labels)
                    ref_chosen_logps = ref_logps[:batch_size]
                    ref_rejected_logps = ref_logps[batch_size:]

                loss, metrics = self.dpo_loss_fn(
                    policy_chosen_logps, policy_rejected_logps,
                    ref_chosen_logps, ref_rejected_logps,
                )

                total_loss += loss.item()
                total_acc += metrics["accuracy"].item()
                total_margin += metrics["reward_margin"].item()
                total_chosen_reward += metrics["chosen_reward"].item()
                total_rejected_reward += metrics["rejected_reward"].item()
                num_batches += 1

        self.policy_model.train()
        if num_batches == 0:
            return {}

        results = {
            "eval_dpo_loss": round(total_loss / num_batches, 4),
            "eval_accuracy": round(total_acc / num_batches, 4),
            "eval_reward_margin": round(total_margin / num_batches, 4),
            "eval_chosen_reward": round(total_chosen_reward / num_batches, 4),
            "eval_rejected_reward": round(total_rejected_reward / num_batches, 4),
        }
        return results

    def train(self) -> Dict[str, Any]:
        self.training_start_time = time.time()

        if is_rank_0():
            print("=" * 80)
            print("       🚀 STAGE 3: DIRECT PREFERENCE OPTIMIZATION (DPO) ENGINE")
            print("=" * 80)
            print(f"  World Size (Total Ranks) : {self.world_size}")
            print(f"  Primary Device           : {self.device}")
            print(f"  Per-GPU Micro-Batch      : {self.micro_batch_size} pairs ({self.micro_batch_size * 2} sequences)")
            print(f"  Gradient Accumulation    : {self.gradient_accumulation_steps} steps")
            print(f"  Effective Global Batch   : {self.effective_global_batch} pairs")
            print(f"  Context Length           : {getattr(self.config, 'context_length', 2048)}")
            print(f"  DPO Beta                 : {self.beta}")
            print(f"  Learning Rate            : {self.learning_rate}")
            print(f"  Target Epochs            : {self.epochs}")
            print(f"  Total Optimizer Steps    : {self.total_steps}")
            print("=" * 80)
            print(f"{'Step':<8} | {'Epoch':<5} | {'Loss':<8} | {'Eval Loss':<10} | {'Acc':<6} | {'Margin':<8} | {'LR':<10} | {'ETA':<8}")
            print("-" * 80)

        step_durations: List[float] = []
        last_step_time = time.perf_counter()
        latest_eval_metrics = {}

        for epoch in range(self.epochs):
            if is_distributed() and hasattr(self.train_loader.sampler, "set_epoch"):
                self.train_loader.sampler.set_epoch(epoch)

            for batch_idx, batch in enumerate(self.train_loader):
                loss_val, metrics, did_step = self.train_step(batch, accum_step=batch_idx)

                if did_step:
                    self.global_step += 1
                    current_lr = self.scheduler.get_last_lr()[0]

                    elapsed = time.perf_counter() - last_step_time
                    step_durations.append(elapsed)
                    if len(step_durations) > 50:
                        step_durations.pop(0)
                    last_step_time = time.perf_counter()

                    # 1. Logging
                    if is_rank_0() and self.global_step % getattr(self.config, "log_interval", 10) == 0:
                        avg_step_time = sum(step_durations) / max(1, len(step_durations))
                        remaining_steps = max(0, self.total_steps - self.global_step)
                        eta_sec = int(remaining_steps * avg_step_time)
                        eta_str = f"{eta_sec // 3600}h {(eta_sec % 3600) // 60:02d}m" if eta_sec >= 3600 else f"{eta_sec // 60}m {eta_sec % 60:02d}s"

                        eval_str = f"{self.best_eval_loss:.4f}" if self.best_eval_loss != float("inf") else "N/A"
                        print(
                            f"{self.global_step:<8} | {epoch:<5} | {loss_val:<8.4f} | {eval_str:<10} | "
                            f"{metrics['accuracy']:<6.2f} | {metrics['reward_margin']:<8.3f} | {current_lr:<10.2e} | {eta_str:<8}"
                        )

                    # 2. Evaluation Pass
                    if self.eval_dataset is not None and self.global_step % getattr(self.config, "eval_interval", 100) == 0:
                        eval_metrics = self.evaluate()
                        latest_eval_metrics = eval_metrics
                        if is_rank_0():
                            eval_loss = eval_metrics.get("eval_dpo_loss", loss_val)
                            print(f"[Evaluation @ Step {self.global_step}] Loss: {eval_loss:.4f} | Acc: {eval_metrics.get('eval_accuracy', 0.0):.2%} | Margin: {eval_metrics.get('eval_reward_margin', 0.0):.3f}")

                            if eval_loss < self.best_eval_loss:
                                self.best_eval_loss = eval_loss
                                best_path = os.path.join(self.output_dir, "best_checkpoint_medium_dpo.pt")
                                raw_model = unwrap_model(self.policy_model)
                                model_cfg = getattr(raw_model, "model_config", None) or getattr(raw_model, "config", None)
                                model_cfg_dict = (
                                    model_cfg.to_dict()
                                    if hasattr(model_cfg, "to_dict")
                                    else (asdict(model_cfg) if hasattr(model_cfg, "__dataclass_fields__") else vars(model_cfg))
                                )
                                torch.save({
                                    "step": self.global_step,
                                    "epoch": epoch,
                                    "model_state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                                    "model_config": model_cfg_dict,
                                    "best_eval_loss": self.best_eval_loss,
                                    "eval_metrics": eval_metrics,
                                }, best_path)
                                print(f"  🏆 Saved new BEST DPO checkpoint to: {best_path}")

                            # Early Stopping Check
                            should_stop, _ = self.early_stopping.step(eval_loss)
                            if should_stop:
                                print(f"[EarlyStopping] Triggered at step {self.global_step}. Stopping DPO training.")
                                break

                    # 3. Checkpoint Saving & Rotation
                    if self.global_step % getattr(self.config, "checkpoint_interval", 500) == 0:
                        barrier()
                        model_cfg = getattr(self.policy_model, "model_config", None) or getattr(self.policy_model, "config", None)
                        self.checkpoint_manager.save_checkpoint(
                            file_name=f"checkpoint_dpo_step_{self.global_step}.pt",
                            model=self.policy_model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            config=self.config,
                            step=self.global_step,
                            epoch=epoch,
                            best_loss=self.best_eval_loss,
                            is_periodic=True,
                            model_config=model_cfg if isinstance(model_cfg, ModelConfig) else None,
                            world_size=self.world_size,
                            global_batch_size=self.effective_global_batch,
                            local_batch_size=self.micro_batch_size,
                            gradient_accumulation_steps=self.gradient_accumulation_steps,
                            context_length=getattr(self.config, "context_length", 2048),
                            device=self.device,
                        )
                        barrier()

                    if self.global_step >= self.total_steps:
                        break

            if self.global_step >= self.total_steps or getattr(self.early_stopping, "early_stop", False):
                break

        # Save Final Checkpoint
        barrier()
        model_cfg = getattr(self.policy_model, "model_config", None) or getattr(self.policy_model, "config", None)
        self.checkpoint_manager.save_checkpoint(
            file_name="checkpoint_dpo_final.pt",
            model=self.policy_model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            config=self.config,
            step=self.global_step,
            epoch=self.epochs - 1,
            best_loss=self.best_eval_loss,
            is_periodic=False,
            model_config=model_cfg if isinstance(model_cfg, ModelConfig) else None,
            world_size=self.world_size,
            global_batch_size=self.effective_global_batch,
            local_batch_size=self.micro_batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            context_length=getattr(self.config, "context_length", 2048),
            device=self.device,
        )
        barrier()

        # Save Experiment Manifest
        if is_rank_0():
            duration_sec = round(time.time() - self.training_start_time, 2)
            manifest = self.manifest_generator.generate_manifest(
                config=self.config,
                global_step=self.global_step,
                best_eval_loss=self.best_eval_loss,
                training_duration_seconds=duration_sec,
                eval_metrics=latest_eval_metrics,
            )
            manifest_path = self.manifest_generator.save_manifest(manifest)
            print(f"[Manifest] Saved Stage 3 DPO experiment manifest to: {manifest_path}")

        return {"global_step": self.global_step, "best_eval_loss": self.best_eval_loss}
