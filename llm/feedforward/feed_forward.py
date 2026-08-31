"""
GPTFeedForward module implementing the position-wise Feed Forward Network (MLP).
"""

import os
from typing import Optional, Union
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from .activation import ActivationFactory
from .config import FeedForwardConfig
from .exceptions import InvalidFeedForwardError
from .initializer import FeedForwardInitializer
from .validator import validate_ffn_input


class GPTFeedForward(nn.Module):
    """
    Production Feed Forward Network (MLP) for custom GPT models.
    
    Architecture:
        Input:  (batch_size, context_length, d_model)
        ↓
        fc1:    Linear(d_model -> 4 * d_model)
        ↓
        act:    GELU Activation (or ReLU, SiLU, Swish)
        ↓
        fc2:    Linear(4 * d_model -> d_model)
        ↓
        drop:   Dropout(p=dropout)
        ↓
        Output: (batch_size, context_length, d_model)
    """

    def __init__(
        self,
        config: Union[ModelConfig, FeedForwardConfig],
        init_scheme: str = "normal",
        seed: Optional[int] = None,
    ) -> None:
        """
        Initialize GPTFeedForward module.
        
        Args:
            config: ModelConfig or FeedForwardConfig instance.
            init_scheme: Weight initialization scheme ('normal', 'uniform', 'xavier_uniform', etc.).
            seed: Optional seed for reproducible weight initialization.
        """
        super().__init__()

        if isinstance(config, ModelConfig):
            self.config = FeedForwardConfig.from_model_config(config)
        elif isinstance(config, FeedForwardConfig):
            self.config = config
        else:
            raise InvalidFeedForwardError(f"Unsupported config type: {type(config)}")

        d_model = self.config.embedding_dim
        d_mlp = self.config.mlp_hidden_dim
        self.is_swiglu = self.config.activation.lower() in ["swiglu", "swi_glu"]

        if self.is_swiglu:
            # SwiGLU Gated Architecture: Gate + Up + Down projections
            self.w_gate = nn.Linear(d_model, d_mlp, bias=self.config.bias)
            self.w_up = nn.Linear(d_model, d_mlp, bias=self.config.bias)
            self.w_down = nn.Linear(d_mlp, d_model, bias=self.config.bias)
            self.act = nn.SiLU()
        else:
            # Standard 2-layer MLP (GPT-2 / GPT-3)
            self._c_fc = nn.Linear(d_model, d_mlp, bias=self.config.bias)
            self.act = ActivationFactory.create(self.config.activation)
            self._c_proj = nn.Linear(d_mlp, d_model, bias=self.config.bias)

        # Dropout regularization layer
        self.dropout = nn.Dropout(p=self.config.dropout)

        # Apply requested weight initialization scheme
        FeedForwardInitializer.initialize(
            ffn=self,
            scheme=init_scheme,
            std=0.02,
            seed=seed,
        )

    @property
    def fc1(self) -> nn.Linear:
        """Expose expanding linear projection layer (d_model -> d_mlp)."""
        return self.w_gate if self.is_swiglu else self._c_fc

    @property
    def fc2(self) -> nn.Linear:
        """Expose contracting linear projection layer (d_mlp -> d_model)."""
        return self.w_down if self.is_swiglu else self._c_proj

    @property
    def c_proj(self) -> nn.Linear:
        """Expose output projection layer for scaling and inspection."""
        return self.w_down if self.is_swiglu else self._c_proj

    @property
    def c_fc(self) -> nn.Linear:
        """Expose input projection layer for inspection."""
        return self.w_gate if self.is_swiglu else self._c_fc

    @property
    def embedding_dim(self) -> int:
        """Return input/output hidden dimension d_model."""
        return self.config.embedding_dim

    @property
    def mlp_hidden_dim(self) -> int:
        """Return expanded MLP hidden dimension d_mlp."""
        return self.config.mlp_hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass processing token feature vectors independently.
        
        Args:
            x: Input activation tensor of shape (batch_size, sequence_length, embedding_dim).
            
        Returns:
            Output activation tensor of shape (batch_size, sequence_length, embedding_dim).
        """
        # Validate activation tensor shape, dtypes, and NaN/Inf bounds
        validate_ffn_input(x, self.config.embedding_dim)

        if self.is_swiglu:
            # SwiGLU: (SiLU(x @ W_gate) * (x @ W_up)) @ W_down
            gate = self.act(self.w_gate(x))
            up = self.w_up(x)
            out = self.w_down(gate * up)
        else:
            # Standard MLP: act(x @ c_fc) @ c_proj
            h = self._c_fc(x)
            h_act = self.act(h)
            out = self._c_proj(h_act)

        return self.dropout(out)

    def save_weights(self, file_path: str) -> None:
        """Save FFN state_dict weights to file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        torch.save(self.state_dict(), file_path)

    def load_weights(self, file_path: str) -> None:
        """Load FFN state_dict weights from file."""
        state_dict = torch.load(file_path, weights_only=True)
        self.load_state_dict(state_dict)
