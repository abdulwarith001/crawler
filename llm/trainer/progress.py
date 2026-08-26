"""
EarlyStopping module monitoring validation loss and stopping training if loss plateaus.
"""

from typing import Optional, Tuple


class EarlyStopping:
    """
    Early stopping controller monitoring validation loss.
    """

    def __init__(
        self,
        patience: Optional[int] = None,
        min_delta: float = 1e-4,
    ) -> None:
        """
        Initialize EarlyStopping controller.
        
        Args:
            patience: Maximum allowed evaluations without improvement (default: None).
            min_delta: Minimum required loss decrease float (default: 1e-4).
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.patience_counter = 0

    def step(self, eval_loss: float) -> Tuple[bool, bool]:
        """
        Check validation loss against best recorded loss.
        
        Args:
            eval_loss: Current evaluation loss float.
            
        Returns:
            Tuple of (should_stop_bool, is_new_best_bool).
        """
        if eval_loss < (self.best_loss - self.min_delta):
            self.best_loss = eval_loss
            self.patience_counter = 0
            return False, True  # (do not stop, is_new_best=True)

        self.patience_counter += 1
        should_stop = self.patience is not None and self.patience_counter >= self.patience
        return should_stop, False

    def __call__(self, eval_loss: float) -> bool:
        """Allow EarlyStopping to be called directly: early_stopping(loss) -> should_stop."""
        should_stop, _ = self.step(eval_loss)
        return should_stop

    @property
    def early_stop(self) -> bool:
        """Check if patience has been exceeded."""
        return self.patience is not None and self.patience_counter >= self.patience
