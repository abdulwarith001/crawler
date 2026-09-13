"""
GPTModel module implementing the complete decoder-only GPT Language Model.
"""

import os
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn

from llm.config.model_config import ModelConfig
from llm.normalization import GPTLayerNorm
from llm.transformer.transformer_block import GPTTransformerBlock
from .config import GPTConfig
from .embedding_stack import EmbeddingStack
from .exceptions import InvalidGPTConfigError
from .language_model_head import LanguageModelHead
from .weight_tying import WeightTying


class GPTModel(nn.Module):
    """
    Production GPT Language Model (Decoder-Only Transformer).
    
    End-to-End Architecture (GPT-2 / GPT-3 style):
        Input Token IDs (B, L)
        ↓
        EmbeddingStack: Token Embedding + Learned Position Embedding + Dropout
        ↓ (B, L, d_model)
        ModuleList: N × GPTTransformerBlock
        ↓ (B, L, d_model)
        Final GPTLayerNorm: ln_f(x)
        ↓ (B, L, d_model)
        LanguageModelHead: Linear(d_model -> vocab_size) [Weight-Tied to TokenEmbedding]
        ↓ (B, L, vocab_size)
        Vocabulary Logits (B, L, V)
    """

    def __init__(
        self,
        config: Union[ModelConfig, GPTConfig],
        seed: Optional[int] = None,
    ) -> None:
        """
        Initialize GPTModel.
        
        Args:
            config: ModelConfig or GPTConfig instance.
            seed: Optional random seed for reproducible weight initialization.
        """
        super().__init__()

        if isinstance(config, ModelConfig):
            self.model_config = config
            self.config = GPTConfig.from_model_config(config)
        elif isinstance(config, GPTConfig):
            self.config = config
            self.model_config = ModelConfig(
                vocab_size=config.vocab_size,
                context_length=config.context_length,
                embedding_dim=config.embedding_dim,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                mlp_hidden_dim=config.mlp_hidden_dim,
                activation=config.activation,
                dropout=config.dropout,
                bias=config.bias,
                tie_embeddings=config.weight_tying,
                layer_norm_eps=config.layer_norm_eps,
                device=config.device,
                dtype=config.dtype,
            )
        else:
            raise InvalidGPTConfigError(f"Unsupported config type: {type(config)}")

        if seed is not None:
            torch.manual_seed(seed)

        # 1. Embedding Stack (Token + Position Embeddings)
        self.embedding_stack = EmbeddingStack(self.model_config)

        # 2. Transformer Decoder Stack (N x GPTTransformerBlock)
        self.blocks = nn.ModuleList([
            GPTTransformerBlock(self.model_config, block_idx=i, seed=seed)
            for i in range(self.config.num_layers)
        ])

        # 3. Final Layer Normalization
        self.ln_f = GPTLayerNorm(self.model_config)

        # 4. Language Modeling Head
        self.lm_head = LanguageModelHead(self.model_config)

        # 5. Apply Weight Tying if enabled
        if self.config.weight_tying:
            WeightTying.tie(self.embedding_stack, self.lm_head)

    @property
    def num_parameters(self) -> int:
        """Return total number of unique parameters (accounting for tied weights)."""
        return sum(p.numel() for p in set(self.parameters()))

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        return_trace: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        """
        Forward pass processing input token IDs or continuous embeddings into vocabulary prediction logits.
        
        Args:
            input_ids: Optional 2D integer tensor of shape (batch_size, sequence_length).
            inputs_embeds: Optional 3D float tensor of shape (batch_size, sequence_length, embedding_dim).
            mask: Optional 4D attention mask tensor.
            return_trace: Whether to return a dictionary tracing all intermediate layer tensor shapes.
            
        Returns:
            3D float tensor of vocabulary logits of shape (batch_size, sequence_length, vocab_size)
            (or tuple of (logits, trace_dict) if return_trace=True).
        """
        trace = {}

        if inputs_embeds is not None:
            if not isinstance(inputs_embeds, torch.Tensor):
                raise InvalidGPTConfigError("Input inputs_embeds must be a PyTorch torch.Tensor")
            if inputs_embeds.dim() != 3:
                raise InvalidGPTConfigError(
                    f"Input inputs_embeds must be a 3D tensor (batch_size, sequence_length, embedding_dim), got shape {tuple(inputs_embeds.shape)}"
                )
            batch_size, seq_len, embed_dim = inputs_embeds.shape
            if embed_dim != self.config.embedding_dim:
                raise InvalidGPTConfigError(
                    f"inputs_embeds embedding_dim ({embed_dim}) does not match configured embedding_dim ({self.config.embedding_dim})"
                )
            if seq_len > self.config.context_length:
                raise InvalidGPTConfigError(
                    f"Sequence length ({seq_len}) exceeds configured maximum context_length ({self.config.context_length})"
                )
            if return_trace:
                trace["inputs_embeds_shape"] = tuple(inputs_embeds.shape)
            x = self.embedding_stack(inputs_embeds=inputs_embeds)
        else:
            if input_ids is None or not isinstance(input_ids, torch.Tensor):
                raise InvalidGPTConfigError("Either input_ids or inputs_embeds must be provided as a PyTorch torch.Tensor")
            if input_ids.dim() != 2:
                raise InvalidGPTConfigError(
                    f"Input input_ids must be a 2D tensor (batch_size, sequence_length), got shape {tuple(input_ids.shape)}"
                )
            batch_size, seq_len = input_ids.shape
            if seq_len > self.config.context_length:
                raise InvalidGPTConfigError(
                    f"Sequence length ({seq_len}) exceeds configured maximum context_length ({self.config.context_length})"
                )
            if return_trace:
                trace["input_ids_shape"] = tuple(input_ids.shape)
            x = self.embedding_stack(input_ids=input_ids)

        if return_trace:
            trace["embeddings_shape"] = tuple(x.shape)

        # 2. Transformer Decoder Stack: N x (B, L, d_model) -> (B, L, d_model)
        for i, block in enumerate(self.blocks):
            x = block(x, mask=mask)
            if return_trace:
                trace[f"block_{i}_shape"] = tuple(x.shape)

        # 3. Final Layer Normalization: (B, L, d_model) -> (B, L, d_model)
        x = self.ln_f(x)
        if return_trace:
            trace["ln_f_shape"] = tuple(x.shape)

        # 4. Language Modeling Head: (B, L, d_model) -> (B, L, vocab_size)
        logits = self.lm_head(x)
        if return_trace:
            trace["logits_shape"] = tuple(logits.shape)

        if return_trace:
            return logits, trace
        return logits

    def save_weights(self, file_path: str) -> None:
        """Save complete GPT model state_dict weights to file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        torch.save(self.state_dict(), file_path)

    def load_weights(self, file_path: str) -> None:
        """Load complete GPT model state_dict weights from file."""
        state_dict = torch.load(file_path, weights_only=True)
        self.load_state_dict(state_dict)

        # Re-enforce weight tying after loading state_dict if enabled
        if self.config.weight_tying:
            WeightTying.tie(self.embedding_stack, self.lm_head)
