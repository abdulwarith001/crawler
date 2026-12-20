"""
GPTTrainer orchestrator class conducting complete multi-epoch GPT training runs.
"""

import math
import os
import time
from typing import Any, Dict, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from llm.config.defaults import get_preset
from llm.config.model_config import ModelConfig
from llm.gpt.model import GPTModel
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.optimizer.adamw import GPTAdamW
from llm.scheduler.base_scheduler import BaseScheduler
from llm.scheduler.scheduler_factory import SchedulerFactory

from .checkpoint_manager import CheckpointManager
from .config import TrainerConfig
from .evaluator import Evaluator
from .exceptions import InvalidTrainerConfigError
from .history_manager import TrainingHistoryManager
from .logger import TrainerLogger
from .manifest_generator import ManifestGenerator
from .metrics import MetricsTracker
from .progress import EarlyStopping
from .training_loop import TrainingLoop
from .validator import validate_trainer_setup


from llm.trainer.distributed import (
    barrier,
    cleanup_distributed,
    gather_dataset_states,
    get_local_rank,
    get_rank,
    get_world_size,
    is_distributed,
    is_rank_0,
    restore_dataset_state,
    unwrap_model,
)
import torch.distributed as dist
import signal


class GPTTrainer:
    """
    Master Trainer class orchestrating GPT training, autograd backward passes, gradient accumulation,
    evaluation loops, checkpointing, and progress logging with PyTorch DistributedDataParallel (DDP) support.
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        config: Optional[TrainerConfig] = None,
        model_config: Optional[ModelConfig] = None,
        optimizer: Optional[GPTAdamW] = None,
        scheduler: Optional[BaseScheduler] = None,
        loss_fn: Optional[GPTCrossEntropyLoss] = None,
        preset_name: Optional[str] = None,
        dataset_dir: str = "data",
    ) -> None:
        """
        Initialize GPTTrainer.
        """
        self.config = config or TrainerConfig()
        self.model_config = model_config or (model.model_config if hasattr(model, "model_config") else get_preset("tiny"))
        self.preset_name = preset_name
        self.dataset_dir = dataset_dir

        # 1. Set Seed & Target Device
        torch.manual_seed(self.config.seed)
        if self.config.device == "auto":
            if is_distributed() and torch.cuda.is_available():
                self.device = torch.device(f"cuda:{get_local_rank()}")
            else:
                self.device = torch.device(
                    "cuda"
                    if torch.cuda.is_available()
                    else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
                )
        else:
            self.device = torch.device(self.config.device)

        if torch.cuda.is_available() and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

        self.model = model.to(self.device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader

        validate_trainer_setup(self.model, self.train_dataloader, self.val_dataloader, self.config)

        # 2. Compile model if requested and supported
        if self.config.compile_model and hasattr(torch, "compile"):
            try:
                self.model = torch.compile(self.model)
            except Exception as e:
                if is_rank_0():
                    print(f"[Trainer Warning] torch.compile not supported on this environment: {e}")

        # 3. Wrap in DistributedDataParallel if running in multi-GPU distributed mode (skip if already FSDP/DDP wrapped)
        if is_distributed():
            already_wrapped = isinstance(self.model, torch.nn.parallel.DistributedDataParallel)
            if not already_wrapped:
                try:
                    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
                    already_wrapped = isinstance(self.model, FSDP)
                except Exception:
                    pass
            if not already_wrapped:
                device_ids = [get_local_rank()] if self.device.type == "cuda" else None
                self.model = torch.nn.parallel.DistributedDataParallel(
                    self.model,
                    device_ids=device_ids,
                    find_unused_parameters=False,
                )

        # 4. Instantiate Loss Function
        self.loss_fn = (loss_fn or GPTCrossEntropyLoss(self.model_config)).to(self.device)

        # 5. Instantiate Optimizer & Scheduler
        self.optimizer = optimizer or GPTAdamW(
            model=self.model,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            max_grad_norm=self.config.gradient_clipping,
        )

        if self.config.max_steps:
            total_steps = self.config.max_steps
        else:
            try:
                total_steps = self.config.epochs * len(self.train_dataloader) // self.config.gradient_accumulation_steps
            except (TypeError, Exception):
                total_steps = 100000
        effective_warmup_steps = min(self.config.warmup_steps, max(1, total_steps))

        self.scheduler = scheduler or SchedulerFactory.create(
            optimizer=self.optimizer,
            strategy="warmup_cosine",
            max_learning_rate=self.config.learning_rate,
            min_learning_rate=self.config.min_learning_rate,
            warmup_steps=effective_warmup_steps,
            total_training_steps=max(1, total_steps),
        )

        # 6. Resolve Version & Output Directory: checkpoints/<version>/
        base_output_dir = self.config.output_directory
        if self.config.version:
            self.model_version = self.config.version if (self.config.version.startswith("v") or self.config.version.startswith("V")) else f"v{self.config.version}"
        else:
            next_ver_num = ManifestGenerator.get_next_version(base_output_dir)
            self.model_version = f"v{next_ver_num}"

        if os.path.basename(os.path.normpath(base_output_dir)).lower() == self.model_version.lower():
            self.versioned_output_dir = base_output_dir
        else:
            self.versioned_output_dir = os.path.join(base_output_dir, self.model_version)

        if is_rank_0():
            os.makedirs(self.versioned_output_dir, exist_ok=True)
        inferred_preset = self.preset_name or ManifestGenerator._infer_preset_name(self.model_config)
        self.model_name = ManifestGenerator().generate_model_name(inferred_preset, self.model_version)

        # 7. Instantiate Auxiliary Components
        self.training_loop = TrainingLoop(self.config, self.device)
        self.checkpoint_manager = CheckpointManager(
            self.versioned_output_dir,
            max_to_keep=self.config.max_checkpoints_to_keep,
        )
        self.history_manager = TrainingHistoryManager(output_dir="training")
        self.metrics_tracker = MetricsTracker(total_steps=max(1, total_steps))
        self.early_stopping = EarlyStopping(patience=self.config.patience, min_delta=self.config.min_delta)
        self.manifest_generator = ManifestGenerator(output_dir=self.versioned_output_dir)

        # State tracking
        self.state = "RUNNING"
        self.global_step = 0
        self.current_epoch = 0
        self.best_eval_loss = float("inf")
        self._last_train_loss: Optional[float] = None
        self._best_train_loss: Optional[float] = None
        self._shutdown_requested = False
        self.cumulative_training_seconds: float = 0.0
        self.session_start_time: float = time.time()

        # Register non-blocking signal handlers for graceful spot/preemption shutdown
        def _signal_handler(signum, frame):
            if self._shutdown_requested:
                if is_rank_0():
                    print("\n[Trainer] Graceful shutdown already in progress. Ignoring additional SIGINT/Ctrl+C until checkpointing completes.")
                return

            self._shutdown_requested = True
            self.state = "SHUTDOWN_REQUESTED"
            if is_rank_0():
                print(f"\n[Trainer] SIGINT received — graceful shutdown requested. Pressing Ctrl+C again will be ignored until checkpointing completes.")

        try:
            signal.signal(signal.SIGTERM, _signal_handler)
            signal.signal(signal.SIGINT, _signal_handler)
        except Exception:
            pass

        # 8. Resume from Checkpoint if requested
        if self.config.resume_checkpoint:
            meta = self.checkpoint_manager.load_checkpoint(
                checkpoint_path=self.config.resume_checkpoint,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                device=self.device,
                weights_only=bool(self.config.weights_only),
                target_model_config=self.model_config,
            )
            self.global_step = meta["step"]
            self.current_epoch = meta["epoch"]
            self.best_eval_loss = meta["best_loss"]
            self.cumulative_training_seconds = meta.get("cumulative_training_seconds", 0.0)
            if is_rank_0() and self.cumulative_training_seconds > 0:
                print(f"[Trainer] Resumed cumulative active training duration: {self.cumulative_training_seconds/3600.0:.2f} hours ({self.cumulative_training_seconds:,.1f}s)")

            # Fast-forward sampler cursor or restore streaming dataset pointer
            samples_consumed = meta.get("samples_consumed", 0)
            if samples_consumed > 0 and hasattr(self.train_dataloader, "sampler"):
                local_cursor = samples_consumed // get_world_size()
                if hasattr(self.train_dataloader.sampler, "set_cursor"):
                    self.train_dataloader.sampler.set_cursor(local_cursor)

            ds_payload = meta.get("dataset_states") or meta.get("dataset_state")
            if ds_payload:
                ds = getattr(self.train_dataloader, "dataset", None)
                if ds is not None:
                    restored = restore_dataset_state(ds, ds_payload, get_rank())
                    if restored and hasattr(ds, "current_shard_idx"):
                        print(f"[Dataset Rank {get_rank()}] Resumed streaming pointer at Shard {getattr(ds, 'current_shard_idx', 0)}, Token Offset {getattr(ds, 'token_offset', 0):,}.")
                    elif restored and is_rank_0():
                        print(f"[Dataset] Resumed multi-source streaming dataset pointer.")

            additional_epochs = self.config.epochs if self.config.epochs <= self.current_epoch else (self.config.epochs - self.current_epoch)
            additional_epochs = max(1, additional_epochs)
            self.config.epochs = self.current_epoch + additional_epochs

            if self.config.max_steps is not None:
                resumed_total_steps = self.config.max_steps
            else:
                steps_per_epoch = len(self.train_dataloader) // self.config.gradient_accumulation_steps
                additional_steps = additional_epochs * steps_per_epoch
                resumed_total_steps = self.global_step + additional_steps

            self.metrics_tracker.total_steps = max(1, resumed_total_steps)
            self.metrics_tracker.set_start_step(self.global_step)

            if is_rank_0():
                print(f"[Trainer] Successfully resumed training from step {self.global_step} (Epoch {self.current_epoch}, target end epoch: {self.config.epochs}, target total steps: {resumed_total_steps:,})")

    def _get_total_elapsed_seconds(self) -> float:
        """Calculate total cumulative active GPU training seconds across current and previous runs."""
        return round(self.cumulative_training_seconds + max(0.0, time.time() - self.session_start_time), 2)

    def print_model_summary(self) -> None:
        """
        Print a comprehensive model architecture and parameter summary.
        Parameter counts are computed directly from the instantiated model.
        """
        param_counts = ManifestGenerator.count_parameters(self.model)
        mc = self.model_config
        fmt = ManifestGenerator._format_param_count

        print()
        print("=" * 62)
        print("              MODEL ARCHITECTURE SUMMARY")
        print("=" * 62)
        print(f"  Model Name            : {self.model_name}")
        print(f"  Model Version         : {self.model_version}")
        print(f"  Preset                : {self.preset_name or ManifestGenerator._infer_preset_name(mc)}")
        print("-" * 62)
        print(f"  Total Parameters      : {fmt(param_counts['total'])}")
        print(f"  Trainable Parameters  : {fmt(param_counts['trainable'])}")
        print(f"  Non-Trainable Params  : {fmt(param_counts['non_trainable'])}")
        print(f"  Embedding Parameters  : {fmt(param_counts['embedding'])}")
        print("-" * 62)
        print(f"  Vocabulary Size       : {mc.vocab_size:,}")
        print(f"  Embedding Dimension   : {mc.embedding_dim}")
        print(f"  Transformer Layers    : {mc.num_layers}")
        print(f"  Attention Heads       : {mc.num_heads}")
        print(f"  Head Dimension        : {mc.head_dim}")
        print(f"  MLP Dimension         : {mc.mlp_hidden_dim}")
        print(f"  Context Length        : {mc.context_length}")
        print(f"  Positional Encoding   : {'Rotary (RoPE)' if mc.rotary_embeddings else 'Learned'}")
        print(f"  Normalization         : LayerNorm (eps={mc.layer_norm_eps})")
        print(f"  Activation            : {mc.activation.upper()}")
        print(f"  Attention Impl        : {'FlashAttention (SDPA)' if mc.flash_attention else 'Standard'}")
        print(f"  Dropout               : {mc.dropout}")
        print(f"  Weight Tying          : {'Yes' if mc.tie_embeddings else 'No'}")
        print(f"  Gradient Checkpointing: {'Yes' if mc.gradient_checkpointing else 'No'}")
        print(f"  Device Target         : {str(self.device)}")
        print("=" * 62)
        print()

    def _print_epoch_roadmap(self) -> None:
        """
        Print epoch-by-step roadmap table showing step ranges per epoch.
        """
        total_epochs = self.config.epochs
        if self.config.max_steps:
            total_steps = self.config.max_steps
            steps_per_epoch = max(1, total_steps // max(1, total_epochs))
        else:
            steps_per_epoch = len(self.train_dataloader) // self.config.gradient_accumulation_steps
            total_steps = steps_per_epoch * total_epochs

        world_size = get_world_size()
        global_batch = getattr(self.config, "global_batch_size", None) or (self.config.batch_size * world_size * self.config.gradient_accumulation_steps)
        seq_len = self.model_config.context_length
        tokens_per_step = global_batch * seq_len
        total_tokens = total_steps * tokens_per_step

        print("=" * 62)
        print("                  EPOCH ROADMAP")
        print("=" * 62)
        print(f"  {'Epoch':<10} {'Label':<20} {'Step Range':<22}")
        print("-" * 62)

        for e in range(total_epochs):
            start_step = e * steps_per_epoch
            end_step = (e + 1) * steps_per_epoch - 1
            label = "Current" if e == self.current_epoch else ("Final" if e == total_epochs - 1 else "")
            marker = " <--" if e == self.current_epoch else ""
            print(f"  Epoch {e:<3} {'(' + label + ')' if label else '':<20} Steps {start_step:,} → {end_step:,}{marker}")

        print("-" * 62)
        print(f"  Steps/Epoch       : {steps_per_epoch:,}")
        print(f"  Total Steps       : {total_steps:,}")
        print(f"  Tokens/Step       : {tokens_per_step:,}")
        print(f"  Total Tokens      : {total_tokens:,}")
        print("=" * 62)
        print()

    def train(self) -> Dict[str, Any]:
        """
        Execute full multi-epoch training loop with PyTorch DDP coordination.
        
        Returns:
            Dictionary containing final training metrics.
        """
        self.model.train()
        if is_rank_0():
            self.print_model_summary()
            self._print_epoch_roadmap()
            TrainerLogger.print_header()

        # Record training start time for manifest
        self.manifest_generator.start_training()

        total_batches = len(self.train_dataloader)
        seq_len = self.model_config.context_length
        world_size = get_world_size()
        global_batch = getattr(self.config, "global_batch_size", None) or (self.config.batch_size * world_size * self.config.gradient_accumulation_steps)
        total_dataset_tokens = total_batches * self.config.batch_size * world_size * seq_len

        # Initialize history run metadata and system info (Rank 0 only)
        if is_rank_0():
            self.history_manager.start_run(
                config=self.config,
                model_config=self.model_config,
                dataset_name=getattr(self.config, "dataset_dir", "data"),
                dataset_tokens=total_dataset_tokens,
            )

        samples_consumed = 0
        microsteps_consumed = 0

        for epoch in range(self.current_epoch, self.config.epochs):
            self.current_epoch = epoch
            barrier()
            if hasattr(self.train_dataloader, "set_epoch"):
                self.train_dataloader.set_epoch(epoch)

            for batch_idx, batch in enumerate(self.train_dataloader):
                # Execute micro-batch training step
                loss_val, grad_norm, did_step = self.training_loop.train_step(
                    model=self.model,
                    batch=batch,
                    loss_fn=self.loss_fn,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    accum_step=batch_idx,
                )
                microsteps_consumed += 1
                samples_consumed += (self.config.batch_size * world_size)

                if did_step:
                    self.global_step += 1
                    current_lr = self.scheduler.get_last_lr()[0]

                    # Track training loss
                    self._last_train_loss = loss_val
                    if self._best_train_loss is None or loss_val < self._best_train_loss:
                        self._best_train_loss = loss_val

                    # 1. Print Log Output (Rank 0 only)
                    if is_rank_0() and self.global_step % self.config.log_interval == 0:
                        metrics = self.metrics_tracker.compute_metrics(
                            step=self.global_step,
                            epoch=self.current_epoch,
                            train_loss=loss_val,
                            learning_rate=current_lr,
                            batch_size=global_batch,
                            seq_len=seq_len,
                            gradient_norm=grad_norm,
                            eval_loss=None if self.best_eval_loss == float("inf") else self.best_eval_loss,
                        )
                        TrainerLogger.log_metrics(metrics)

                    self.metrics_tracker.reset_step_timer()

                    # 2. Run Distributed Evaluation Pass
                    if self.val_dataloader is not None and self.global_step % self.config.eval_interval == 0:
                        barrier()
                        eval_loss, eval_ppl = Evaluator.evaluate(
                            model=self.model,
                            dataloader=self.val_dataloader,
                            loss_fn=self.loss_fn,
                            device=self.device,
                        )
                        barrier()

                        if is_rank_0():
                            metrics = self.metrics_tracker.compute_metrics(
                                step=self.global_step,
                                epoch=self.current_epoch,
                                train_loss=loss_val,
                                learning_rate=current_lr,
                                batch_size=global_batch,
                                seq_len=seq_len,
                                gradient_norm=grad_norm,
                                eval_loss=eval_loss,
                            )
                            TrainerLogger.log_metrics(metrics)

                            # Record to training_history.json and latest_run.json
                            self.history_manager.append_history(metrics)
                            tag = self._get_preset_tag()
                            current_ckpt_name = f"checkpoint_{tag}_step_{self.global_step}.pt"
                            self.history_manager.update_latest(
                                step=self.global_step,
                                epoch=self.current_epoch,
                                train_loss=loss_val,
                                eval_loss=eval_loss,
                                best_eval_loss=self.best_eval_loss if self.best_eval_loss != float("inf") else eval_loss,
                                perplexity=eval_ppl,
                                checkpoint_path=os.path.join(self.versioned_output_dir, current_ckpt_name),
                            )

                        # Check Early Stopping & Save Best Checkpoint
                        should_stop, is_best = self.early_stopping.step(eval_loss)
                        if is_best:
                            self.best_eval_loss = eval_loss
                            tag = self._get_preset_tag()
                            ds_states = gather_dataset_states(getattr(self.train_dataloader, "dataset", None))
                            self.checkpoint_manager.save_checkpoint(
                                file_name=f"best_checkpoint_{tag}.pt",
                                model=self.model,
                                optimizer=self.optimizer,
                                scheduler=self.scheduler,
                                config=self.config,
                                step=self.global_step,
                                epoch=self.current_epoch,
                                best_loss=self.best_eval_loss,
                                model_config=self.model_config,
                                model_version=self.model_version,
                                samples_consumed=samples_consumed,
                                microsteps_consumed=microsteps_consumed,
                                sampler_epoch=self.current_epoch,
                                world_size=world_size,
                                global_batch_size=global_batch,
                                local_batch_size=self.config.batch_size,
                                gradient_accumulation_steps=self.config.gradient_accumulation_steps,
                                tokens_per_step=global_batch * seq_len,
                                context_length=seq_len,
                                device=self.device,
                                dataset_states=ds_states,
                                cumulative_training_seconds=self._get_total_elapsed_seconds(),
                            )
                        if should_stop:
                            if is_rank_0():
                                print(f"\n[Trainer] Early stopping triggered after {self.config.patience} evaluations without improvement.")
                            return self._get_final_summary()

                    # 3. Save Periodic Checkpoint
                    if self.global_step % self.config.checkpoint_interval == 0:
                        tag = self._get_preset_tag()
                        barrier()
                        ds_states = gather_dataset_states(getattr(self.train_dataloader, "dataset", None))
                        self.checkpoint_manager.save_checkpoint(
                            file_name=f"checkpoint_{tag}_step_{self.global_step}.pt",
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            config=self.config,
                            step=self.global_step,
                            epoch=self.current_epoch,
                            best_loss=self.best_eval_loss,
                            is_periodic=True,
                            model_config=self.model_config,
                            model_version=self.model_version,
                            samples_consumed=samples_consumed,
                            microsteps_consumed=microsteps_consumed,
                            sampler_epoch=self.current_epoch,
                            world_size=world_size,
                            global_batch_size=global_batch,
                            local_batch_size=self.config.batch_size,
                            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
                            tokens_per_step=global_batch * seq_len,
                            context_length=seq_len,
                            device=self.device,
                            dataset_states=ds_states,
                            cumulative_training_seconds=self._get_total_elapsed_seconds(),
                        )
                        barrier()

                    # 4. Handle Safe-Boundary Signal / File-based Stop Shutdown
                    stop_files = ["training/STOP", os.path.join(self.versioned_output_dir, "STOP")]
                    if any(os.path.exists(sf) for sf in stop_files):
                        if not self._shutdown_requested:
                            self._shutdown_requested = True
                            self.state = "SHUTDOWN_REQUESTED"
                            if is_rank_0():
                                print(f"\n[Trainer] 🛑 Graceful stop trigger file detected. Safely completing current optimizer step...")
                                for sf in stop_files:
                                    if os.path.exists(sf):
                                        try:
                                            os.remove(sf)
                                        except Exception:
                                            pass

                    should_shutdown = self._shutdown_requested
                    if is_distributed():
                        flag_tensor = torch.tensor([1 if should_shutdown else 0], dtype=torch.int, device=self.device)
                        dist.all_reduce(flag_tensor, op=dist.ReduceOp.MAX)
                        should_shutdown = (flag_tensor.item() > 0)

                    if should_shutdown:
                        self.state = "SAVING_CHECKPOINT"
                        tag = self._get_preset_tag()
                        ckpt_name = f"checkpoint_{tag}_emergency_step_{self.global_step}.pt"
                        barrier()
                        ds_states = gather_dataset_states(getattr(self.train_dataloader, "dataset", None))
                        if is_rank_0():
                            print(f"\n[Trainer] Reached safe optimizer step {self.global_step}. Saving emergency checkpoint...")
                        saved_path = self.checkpoint_manager.save_checkpoint(
                            file_name=ckpt_name,
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            config=self.config,
                            step=self.global_step,
                            epoch=self.current_epoch,
                            best_loss=self.best_eval_loss,
                            model_config=self.model_config,
                            model_version=self.model_version,
                            samples_consumed=samples_consumed,
                            microsteps_consumed=microsteps_consumed,
                            sampler_epoch=self.current_epoch,
                            world_size=world_size,
                            global_batch_size=global_batch,
                            local_batch_size=self.config.batch_size,
                            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
                            tokens_per_step=global_batch * seq_len,
                            context_length=seq_len,
                            device=self.device,
                            dataset_states=ds_states,
                            cumulative_training_seconds=self._get_total_elapsed_seconds(),
                        )
                        barrier()
                        self.state = "SYNCHRONIZING"
                        self._cleanup_dataloader()
                        self.state = "CLEAN_EXIT"
                        return self._get_final_summary(save_final_checkpoint=False, emergency_checkpoint_path=saved_path, interrupted=True)

                    # Check max_steps cutoff
                    if self.config.max_steps is not None and self.global_step >= self.config.max_steps:
                        if is_rank_0():
                            print(f"\n[Trainer] Reached maximum target steps ({self.config.max_steps}). Training complete.")
                        self._cleanup_dataloader()
                        return self._get_final_summary()

        if is_rank_0():
            print("\n[Trainer] Multi-epoch training completed successfully.")
        self._cleanup_dataloader()
        return self._get_final_summary()

    def _cleanup_dataloader(self) -> None:
        """Gracefully terminate DataLoader background workers to prevent hanging or worker kill signals."""
        try:
            if hasattr(self.train_dataloader, "_iterator") and self.train_dataloader._iterator is not None:
                self.train_dataloader._iterator._shutdown_workers()
        except Exception:
            pass

    def _get_preset_tag(self) -> str:
        """Infer model preset architecture tag for checkpoint filenames."""
        if self.config.checkpoint_prefix:
            return self.config.checkpoint_prefix

        nl = getattr(self.model_config, "num_layers", 12)
        d = getattr(self.model_config, "embedding_dim", 768)
        if nl == 6 and d == 384:
            return "tiny"
        elif nl == 12 and d == 768:
            return "small"
        elif nl == 24 and d == 1024:
            return "medium"
        elif nl == 36 and d == 1280:
            return "large"
        return f"{nl}L_{d}d"

    def _get_final_summary(
        self,
        save_final_checkpoint: bool = True,
        emergency_checkpoint_path: Optional[str] = None,
        interrupted: bool = False,
    ) -> Dict[str, Any]:
        """Generate summary report dictionary, save final checkpoint, and generate model manifest."""
        tag = self._get_preset_tag()
        file_name = f"checkpoint_{tag}_final.pt"
        world_size = get_world_size()
        global_batch = getattr(self.config, "global_batch_size", None) or (self.config.batch_size * world_size * self.config.gradient_accumulation_steps)
        seq_len = self.model_config.context_length

        final_path = emergency_checkpoint_path if (interrupted and emergency_checkpoint_path) else os.path.join(self.versioned_output_dir, file_name)
        if save_final_checkpoint:
            barrier()
            ds_states = gather_dataset_states(getattr(self.train_dataloader, "dataset", None))
            final_path = self.checkpoint_manager.save_checkpoint(
                file_name=file_name,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                config=self.config,
                step=self.global_step,
                epoch=self.current_epoch,
                best_loss=self.best_eval_loss,
                model_config=self.model_config,
                model_version=self.model_version,
                world_size=world_size,
                global_batch_size=global_batch,
                local_batch_size=self.config.batch_size,
                gradient_accumulation_steps=self.config.gradient_accumulation_steps,
                tokens_per_step=global_batch * seq_len,
                context_length=seq_len,
                device=self.device,
                dataset_states=ds_states,
                cumulative_training_seconds=self._get_total_elapsed_seconds(),
            )
            barrier()

            if is_rank_0():
                print(f"[Trainer] Saved final model checkpoint to '{final_path}'")

        best_ckpt_path = os.path.join(self.versioned_output_dir, f"best_checkpoint_{tag}.pt")
        tokens_processed = self.global_step * global_batch * seq_len
        total_elapsed = self._get_total_elapsed_seconds()
        archive_path = None
        if is_rank_0():
            archive_path = self.history_manager.finish_run(
                final_step=self.global_step,
                final_epoch=self.current_epoch,
                best_eval_loss=self.best_eval_loss,
                final_checkpoint=final_path,
                best_checkpoint=best_ckpt_path if os.path.exists(best_ckpt_path) else final_path,
                tokens_processed=tokens_processed,
                total_duration_seconds=total_elapsed,
            )
            print(f"[HistoryManager] Archived completed run summary to '{archive_path}'")

        # Compute tokens/sec
        tokens_per_sec = tokens_processed / total_elapsed if total_elapsed > 0 else 0.0

        # Compute best eval perplexity
        best_eval_ppl = math.exp(self.best_eval_loss) if self.best_eval_loss != float("inf") else None

        manifest_path = None
        if is_rank_0():
            manifest_path = self.manifest_generator.finish_training(
                model=unwrap_model(self.model),
                model_config=self.model_config,
                trainer_config=self.config,
                preset_name=self.preset_name,
                dataset_dir=self.dataset_dir,
                best_train_loss=self._best_train_loss,
                final_train_loss=self._last_train_loss,
                best_eval_loss=self.best_eval_loss if self.best_eval_loss != float("inf") else None,
                final_eval_loss=self.best_eval_loss if self.best_eval_loss != float("inf") else None,
                best_eval_ppl=best_eval_ppl,
                final_eval_ppl=best_eval_ppl,
                total_steps=self.global_step,
                total_tokens_processed=tokens_processed,
                tokens_per_sec=tokens_per_sec,
                best_checkpoint_path=best_ckpt_path if os.path.exists(best_ckpt_path) else final_path,
                final_checkpoint_path=final_path,
                total_duration_seconds=total_elapsed,
            )

        cleanup_distributed()

        return {
            "global_step": self.global_step,
            "total_epochs": self.current_epoch + 1,
            "best_eval_loss": round(self.best_eval_loss, 4) if self.best_eval_loss != float("inf") else None,
            "checkpoint_path": final_path,
            "emergency_checkpoint_path": emergency_checkpoint_path if interrupted else None,
            "interrupted": interrupted,
            "manifest_path": manifest_path,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "device": str(self.device),
            "tokens_per_sec": round(tokens_per_sec, 2),
        }


# Export alias for convenience
Trainer = GPTTrainer
