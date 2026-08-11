"""
TrainerLogger module formatting training progress metrics into clean ASCII log tables.
"""

from typing import Dict, Any


class TrainerLogger:
    """
    Console logger for GPT training runs.
    """

    @staticmethod
    def print_header() -> None:
        """Print log table column headers."""
        print(f"\n{'Step':<8} | {'Epoch':<5} | {'Train Loss':<10} | {'Eval Loss':<10} | {'Perplexity':<10} | {'LR':<10} | {'Grad Norm':<10} | {'Tokens/sec':<10} | {'ETA':<8}", flush=True)
        print("-" * 105, flush=True)

    @staticmethod
    def log_metrics(metrics: Dict[str, Any]) -> None:
        """
        Print single metric row in formatted table.
        
        Args:
            metrics: Dictionary returned by MetricsTracker.compute_metrics.
        """
        step = metrics["step"]
        epoch = metrics["epoch"]
        t_loss = f"{metrics['train_loss']:.4f}"
        e_loss = f"{metrics['eval_loss']:.4f}" if metrics["eval_loss"] is not None else "N/A"
        ppl = f"{metrics['perplexity']:.2f}"
        lr = f"{metrics['learning_rate']:.2e}"
        gn = f"{metrics['gradient_norm']:.4f}"
        tps = f"{metrics['tokens_per_sec']:.1f}"
        eta = metrics.get("eta_str", f"{int(metrics['eta_seconds'])}s")

        print(f"{step:<8} | {epoch:<5} | {t_loss:<10} | {e_loss:<10} | {ppl:<10} | {lr:<10} | {gn:<10} | {tps:<10} | {eta:<8}", flush=True)
