"""
WeightTying module for sharing weight matrices between Token Embedding and LM Head layers.
"""

from .embedding_stack import EmbeddingStack
from .exceptions import WeightTyingError
from .language_model_head import LanguageModelHead


class WeightTying:
    """
    Weight Tying engine enforcing parameter sharing between Token Embedding and Language Modeling Head.
    
    In GPT-2, the output LM head matrix W_lm_head (V x d_model) points to the EXACT same memory buffer
    as the input Token Embedding matrix W_tok_emb (V x d_model):
        W_lm_head = W_tok_emb
        
    Benefits:
    - Saves V x d_model parameters (e.g., 32,000 x 768 = ~24.57M parameters saved!).
    - Enforces duality between input semantic space and output token probability space.
    """

    @staticmethod
    def tie(embedding_stack: EmbeddingStack, lm_head: LanguageModelHead) -> None:
        """
        Tie Language Model Head weights to Token Embedding weights in-place.
        
        Args:
            embedding_stack: EmbeddingStack instance containing TokenEmbedding.
            lm_head: LanguageModelHead instance.
        """
        if embedding_stack.tok_emb.weight.shape != lm_head.lm_head.weight.shape:
            raise WeightTyingError(
                f"Cannot tie weights: TokenEmbedding shape {tuple(embedding_stack.tok_emb.weight.shape)} "
                f"does not match LM Head shape {tuple(lm_head.lm_head.weight.shape)}"
            )

        # Direct reference assignment shares the underlying PyTorch Tensor memory
        lm_head.lm_head.weight = embedding_stack.tok_emb.weight

    @staticmethod
    def is_tied(embedding_stack: EmbeddingStack, lm_head: LanguageModelHead) -> bool:
        """
        Verify if weights are tied (share identical Python object ID and memory reference).
        
        Args:
            embedding_stack: EmbeddingStack instance.
            lm_head: LanguageModelHead instance.
            
        Returns:
            True if weights are tied, False otherwise.
        """
        return id(embedding_stack.tok_emb.weight) == id(lm_head.lm_head.weight)
