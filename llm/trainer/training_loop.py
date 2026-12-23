"""
TrainingLoop module executing single training iterations, gradient accumulation, and AMP mixed-precision.
"""

from typing import Any, Optional, Tuple
import torch
import torch.nn as nn

from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.optimizer.adamw import GPTAdamW
from llm.scheduler.base_scheduler import BaseScheduler
from .config import TrainerConfig


class TrainingLoop:
    """
    Core training iteration engine executing micro-batch forward passes, gradient accumulation,
    mixed-precision AMP scaling, gradient norm clipping, and optimizer step updates.
    """

    def __init__(self, config: TrainerConfig, device: torch.device) -> None:
        """
        Initialize TrainingLoop.
        
        Args:
            config: TrainerConfig instance.
            device: Target execution device.
        """
        self.config = config
        self.device = device

        # Initialize CUDA AMP GradScaler if mixed_precision enabled on CUDA
        self.use_amp = (
            self.config.mixed_precision.lower() in ["fp16", "bf16"]
            and self.device.type == "cuda"
        )
        self.amp_dtype = torch.float16 if self.config.mixed_precision.lower() == "fp16" else torch.bfloat16
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=(self.use_amp and self.config.mixed_precision.lower() == "fp16"))
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=(self.use_amp and self.config.mixed_precision.lower() == "fp16"))

    def _extract_batch(self, batch: Any) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        attn_mask = None
        if hasattr(batch, "input_ids") and (hasattr(batch, "labels") or hasattr(batch, "targets")):
            input_ids = batch.input_ids.to(self.device)
            targets = getattr(batch, "labels", getattr(batch, "targets", None)).to(self.device)
            if getattr(batch, "attention_mask", None) is not None:
                attn_mask = batch.attention_mask.to(self.device)
        elif isinstance(batch, (tuple, list)):
            input_ids, targets = batch[0].to(self.device), batch[1].to(self.device)
            if len(batch) > 2 and isinstance(batch[2], torch.Tensor):
                attn_mask = batch[2].to(self.device)
        elif isinstance(batch, dict):
            input_ids = batch["input_ids"].to(self.device)
            targets = batch.get("targets", batch.get("labels", batch["input_ids"])).to(self.device)
            if batch.get("attention_mask") is not None:
                attn_mask = batch["attention_mask"].to(self.device)
        else:
            input_ids = batch.to(self.device)
            targets = input_ids.clone()

        model_mask = None
        if attn_mask is not None:
            if attn_mask.dim() == 4:
                model_mask = attn_mask.to(torch.bool)
            elif (attn_mask == 0).any():
                seq_len = input_ids.shape[1]
                causal_2d = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=self.device))
                model_mask = causal_2d.unsqueeze(0).unsqueeze(0) & (attn_mask != 0).unsqueeze(1).unsqueeze(2)

        return input_ids, targets, model_mask

    def train_step(
        self,
        model: nn.Module,
        batch: Tuple[torch.Tensor, torch.Tensor],
        loss_fn: GPTCrossEntropyLoss,
        optimizer: GPTAdamW,
        scheduler: BaseScheduler,
        accum_step: int,
    ) -> Tuple[float, float, bool]:
        """
        Execute single micro-batch step pass.
        
        Args:
            model: PyTorch GPTModel instance.
            batch: Tuple of (input_ids, targets) tensors.
            loss_fn: GPTCrossEntropyLoss instance.
            optimizer: GPTAdamW instance.
            scheduler: BaseScheduler instance.
            accum_step: Micro-batch step index inside accumulation loop (0 to accum_steps-1).
            
        Returns:
            Tuple of (loss_float, gradient_norm_float, did_optimizer_step_bool).
        """
        input_ids, targets, model_mask = self._extract_batch(batch)

        # 1. Check if we should synchronize gradients on this micro-step
        is_accumulating = ((accum_step + 1) % self.config.gradient_accumulation_steps != 0)
        sync_context = model.no_sync() if (is_accumulating and hasattr(model, "no_sync")) else None

        from contextlib import nullcontext
        ctx = sync_context if sync_context is not None else nullcontext()

        with ctx:
            # Forward Pass under AMP autocast if enabled
            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    logits = model(input_ids, mask=model_mask)
                    loss = loss_fn(logits, targets)
                    loss = loss / self.config.gradient_accumulation_steps
            else:
                logits = model(input_ids, mask=model_mask)
                loss = loss_fn(logits, targets)
                loss = loss / self.config.gradient_accumulation_steps

            # Backward Autograd Pass
            if self.use_amp and self.config.mixed_precision.lower() == "fp16":
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

        step_loss = float(loss.item()) * self.config.gradient_accumulation_steps
        grad_norm = 0.0
        did_step = False

        # 2. If final micro-batch of accumulation loop -> Clip, Step, & Zero Grad
        if not is_accumulating:
            if self.use_amp and self.config.mixed_precision.lower() == "fp16":
                self.scaler.unscale_(optimizer.optimizer)
                grad_norm = optimizer.clip_gradients(max_norm=self.config.gradient_clipping)
                self.scaler.step(optimizer.optimizer)
                self.scaler.update()
            else:
                grad_norm = optimizer.clip_gradients(max_norm=self.config.gradient_clipping)
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            did_step = True

        return step_loss, grad_norm, did_step
