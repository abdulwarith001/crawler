"""
GPTTrainer orchestrator class conducting complete multi-epoch GPT training runs.
"""

import os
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
from .metrics import MetricsTracker
from .progress import EarlyStopping
from .training_loop import TrainingLoop
from .validator import validate_trainer_setup


class GPTTrainer:
    """
    Master Trainer class orchestrating GPT training, autograd backward passes, gradient accumulation,
    evaluation loops, checkpointing, and progress logging.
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
    ) -> None:
        """
        Initialize GPTTrainer.
        
        Args:
            model: PyTorch GPTModel instance.
            train_dataloader: Training PyTorch DataLoader instance.
            val_dataloader: Optional validation DataLoader instance.
            config: Optional TrainerConfig instance.
            model_config: Optional ModelConfig instance.
            optimizer: Optional GPTAdamW instance.
            scheduler: Optional BaseScheduler instance.
            loss_fn: Optional GPTCrossEntropyLoss instance.
        """
        self.config = config or TrainerConfig()
        self.model_config = model_config or (model.model_config if hasattr(model, "model_config") else get_preset("tiny"))

        # 1. Set Seed & Target Device
        torch.manual_seed(self.config.seed)
        if self.config.device == "auto":
            self.device = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
            )
        else:
            self.device = torch.device(self.config.device)

        self.model = model.to(self.device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader

        validate_trainer_setup(self.model, self.train_dataloader, self.val_dataloader, self.config)

        # 2. Compile model if requested and supported
        if self.config.compile_model and hasattr(torch, "compile"):
            try:
                self.model = torch.compile(self.model)
            except Exception as e:
                print(f"[Trainer Warning] torch.compile not supported on this environment: {e}")

        # 3. Instantiate Loss Function
        self.loss_fn = (loss_fn or GPTCrossEntropyLoss(self.model_config)).to(self.device)

        # 4. Instantiate Optimizer & Scheduler
        self.optimizer = optimizer or GPTAdamW(
            model=self.model,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            max_grad_norm=self.config.gradient_clipping,
        )

        total_steps = self.config.max_steps or (self.config.epochs * len(self.train_dataloader) // self.config.gradient_accumulation_steps)
        effective_warmup_steps = min(self.config.warmup_steps, max(1, total_steps))

        self.scheduler = scheduler or SchedulerFactory.create(
            optimizer=self.optimizer,
            strategy="warmup_cosine",
            max_learning_rate=self.config.learning_rate,
            min_learning_rate=self.config.min_learning_rate,
            warmup_steps=effective_warmup_steps,
            total_training_steps=max(1, total_steps),
        )

        # 5. Instantiate Auxiliary Components
        self.training_loop = TrainingLoop(self.config, self.device)
        self.checkpoint_manager = CheckpointManager(
            self.config.output_directory,
            max_to_keep=self.config.max_checkpoints_to_keep,
        )
        self.history_manager = TrainingHistoryManager(output_dir="training")
        self.metrics_tracker = MetricsTracker(total_steps=max(1, total_steps))
        self.early_stopping = EarlyStopping(patience=self.config.patience, min_delta=self.config.min_delta)

        # State tracking
        self.global_step = 0
        self.current_epoch = 0
        self.best_eval_loss = float("inf")

        # 6. Resume from Checkpoint if requested
        if self.config.resume_checkpoint:
            meta = self.checkpoint_manager.load_checkpoint(
                checkpoint_path=self.config.resume_checkpoint,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
            )
            self.global_step = meta["step"]
            self.current_epoch = meta["epoch"]
            self.best_eval_loss = meta["best_loss"]
            print(f"[Trainer] Successfully resumed training from step {self.global_step} (Epoch {self.current_epoch})")

    def train(self) -> Dict[str, Any]:
        """
        Execute full multi-epoch training loop.
        
        Returns:
            Dictionary containing final training metrics.
        """
        self.model.train()
        TrainerLogger.print_header()

        total_batches = len(self.train_dataloader)
        seq_len = self.model_config.context_length
        total_dataset_tokens = total_batches * self.config.effective_batch_size * seq_len

        # Initialize history run metadata and system info
        self.history_manager.start_run(
            config=self.config,
            model_config=self.model_config,
            dataset_name=getattr(self.config, "dataset_dir", "data"),
            dataset_tokens=total_dataset_tokens,
        )

        for epoch in range(self.current_epoch, self.config.epochs):
            self.current_epoch = epoch

            for batch_idx, batch in enumerate(self.train_dataloader):
                self.metrics_tracker.reset_step_timer()

                # Execute micro-batch training step
                loss_val, grad_norm, did_step = self.training_loop.train_step(
                    model=self.model,
                    batch=batch,
                    loss_fn=self.loss_fn,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    accum_step=batch_idx,
                )

                if did_step:
                    self.global_step += 1
                    current_lr = self.scheduler.get_last_lr()[0]

                    # 1. Print Log Output
                    if self.global_step % self.config.log_interval == 0:
                        metrics = self.metrics_tracker.compute_metrics(
                            step=self.global_step,
                            epoch=self.current_epoch,
                            train_loss=loss_val,
                            learning_rate=current_lr,
                            batch_size=self.config.effective_batch_size,
                            seq_len=seq_len,
                            gradient_norm=grad_norm,
                            eval_loss=None if self.best_eval_loss == float("inf") else self.best_eval_loss,
                        )
                        TrainerLogger.log_metrics(metrics)

                    # 2. Run Evaluation Pass & Update History Loggers
                    if self.val_dataloader is not None and self.global_step % self.config.eval_interval == 0:
                        eval_loss, eval_ppl = Evaluator.evaluate(
                            model=self.model,
                            dataloader=self.val_dataloader,
                            loss_fn=self.loss_fn,
                            device=self.device,
                        )
                        metrics = self.metrics_tracker.compute_metrics(
                            step=self.global_step,
                            epoch=self.current_epoch,
                            train_loss=loss_val,
                            learning_rate=current_lr,
                            batch_size=self.config.effective_batch_size,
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
                            checkpoint_path=os.path.join(self.config.output_directory, current_ckpt_name),
                        )

                        # Check Early Stopping & Save Best Checkpoint
                        should_stop, is_best = self.early_stopping.step(eval_loss)
                        if is_best:
                            self.best_eval_loss = eval_loss
                            self.checkpoint_manager.save_checkpoint(
                                file_name=f"best_checkpoint_{tag}.pt",
                                model=self.model,
                                optimizer=self.optimizer,
                                scheduler=self.scheduler,
                                config=self.config,
                                step=self.global_step,
                                epoch=self.current_epoch,
                                best_loss=self.best_eval_loss,
                            )
                        if should_stop:
                            print(f"\n[Trainer] Early stopping triggered after {self.config.patience} evaluations without improvement.")
                            return self._get_final_summary()

                    # 3. Save Periodical Checkpoint
                    if self.global_step % self.config.checkpoint_interval == 0:
                        tag = self._get_preset_tag()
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
                        )

                    # Check max_steps cutoff
                    if self.config.max_steps is not None and self.global_step >= self.config.max_steps:
                        print(f"\n[Trainer] Reached maximum target steps ({self.config.max_steps}). Training complete.")
                        return self._get_final_summary()

        print("\n[Trainer] Multi-epoch training completed successfully.")
        return self._get_final_summary()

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

    def _get_final_summary(self) -> Dict[str, Any]:
        """Generate summary report dictionary and save final checkpoint."""
        tag = self._get_preset_tag()
        file_name = f"checkpoint_{tag}_final.pt"
        final_path = self.checkpoint_manager.save_checkpoint(
            file_name=file_name,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            config=self.config,
            step=self.global_step,
            epoch=self.current_epoch,
            best_loss=self.best_eval_loss,
        )
        print(f"[Trainer] Saved final model checkpoint to '{final_path}'")

        best_ckpt_path = os.path.join(self.config.output_directory, f"best_checkpoint_{tag}.pt")
        tokens_processed = self.global_step * self.config.effective_batch_size * self.model_config.context_length
        archive_path = self.history_manager.finish_run(
            final_step=self.global_step,
            final_epoch=self.current_epoch,
            best_eval_loss=self.best_eval_loss,
            final_checkpoint=final_path,
            best_checkpoint=best_ckpt_path if os.path.exists(best_ckpt_path) else final_path,
            tokens_processed=tokens_processed,
        )
        print(f"[HistoryManager] Archived completed run summary to '{archive_path}'")

        return {
            "global_step": self.global_step,
            "total_epochs": self.current_epoch + 1,
            "best_eval_loss": round(self.best_eval_loss, 4) if self.best_eval_loss != float("inf") else None,
            "checkpoint_path": final_path,
            "device": str(self.device),
        }
