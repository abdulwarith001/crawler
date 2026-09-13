"""
Unit tests for Assistant-Only Loss Masking Module.
"""

import os
import pytest
from llm.sft.formatting import SFTFormatter
from llm.sft.masking import SFTMaskingEngine
from llm.tokenizer.tokenizer import Tokenizer


def test_sft_masking_assistant_only():
    tokenizer_path = "models/tokenizer"
    if not os.path.exists(tokenizer_path):
        tokenizer_path = "models/v1_devto/tokenizer"

    if not os.path.exists(tokenizer_path):
        pytest.skip("Tokenizer not found")

    tokenizer = Tokenizer.load(tokenizer_path)

    msgs = [
        {"role": "system", "content": "You are a concise AI."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"},
    ]

    tensors = SFTMaskingEngine.build_sft_tensors(
        messages=msgs,
        tokenizer=tokenizer,
        formatter=SFTFormatter,
        max_context_length=1024,
    )

    input_ids = tensors["input_ids"]
    target_ids = tensors["target_ids"]
    attention_mask = tensors["attention_mask"]

    assert len(input_ids) == len(target_ids) == len(attention_mask)

    # Verify user and system tokens have -100 target mask
    # Find assistant token index
    asst_header_tokens = tokenizer.encode(f"{SFTFormatter.ASSISTANT_HEADER} ", allowed_special=True)
    asst_header_len = len(asst_header_tokens)

    # System and user tokens must all be -100
    user_system_len = len(tokenizer.encode("System: You are a concise AI.\n\nUser: What is 2 + 2?\n\n", allowed_special=True))
    
    for idx in range(user_system_len):
        assert target_ids[idx] == -100

    # Assistant content tokens (after "Assistant: ") must NOT be -100
    asst_content_start = user_system_len + asst_header_len
    for idx in range(asst_content_start, len(target_ids)):
        assert target_ids[idx] != -100
        assert target_ids[idx] == input_ids[idx]
