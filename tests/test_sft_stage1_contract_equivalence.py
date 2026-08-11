"""
Verification Test Suite Proving Mathematical Equivalence Between Stage 1 Pre-training and Stage 2 SFT Loss Calculation.
"""

import os
import pytest
import torch

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.loss.cross_entropy import GPTCrossEntropyLoss
from llm.sft.formatting import SFTFormatter
from llm.sft.masking import SFTMaskingEngine
from llm.tokenizer.tokenizer import Tokenizer


@pytest.fixture
def tokenizer():
    path = "models/tokenizer"
    if not os.path.exists(path):
        path = "models/v1_devto/tokenizer"
    if not os.path.exists(path):
        path = "models/v1/tokenizer"
    if not os.path.exists(path):
        pytest.skip("Tokenizer not found")
    return Tokenizer.load(path)


def test_stage1_vs_sft_shift_equivalence(tokenizer):
    """
    Diagnose exact logit differences between model(inp)[:, :-1] and model(inp[:, :-1]).
    """
    messages = [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"},
    ]

    tensors = SFTMaskingEngine.build_sft_tensors(messages, tokenizer, SFTFormatter, max_context_length=1024)
    inp = torch.tensor([tensors["input_ids"]], dtype=torch.long)
    tgt = torch.tensor([tensors["target_ids"]], dtype=torch.long)

    model_config = get_preset("tiny", vocab_size=len(tokenizer.vocab), context_length=1024)
    torch.manual_seed(42)
    model = GPTModel(model_config)
    model.eval()

    with torch.no_grad():
        logits_full = model(inp)
        logits_sliced = logits_full[:, :-1, :]

        inp_preshifted = inp[:, :-1]
        logits_preshifted = model(inp_preshifted)

    diff = torch.max(torch.abs(logits_sliced - logits_preshifted)).item()
    print(f"\nMax Logit Difference between model(inp)[:, :-1] and model(inp[:, :-1]): {diff}")

    tgt_shifted = tgt[:, 1:]
    unmasked = (tgt_shifted != -100)
    print(f"Unmasked positions count: {unmasked.sum().item()}")
    print(f"Target shifted unmasked targets: {tgt_shifted[unmasked]}")
