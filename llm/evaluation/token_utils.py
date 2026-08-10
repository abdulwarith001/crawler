"""
Token representation utilities for safe string decoding, special character handling,
and roundtrip verification.
"""

from typing import List, Tuple, Any


def decode_single_token(tokenizer: Any, token_id: int) -> str:
    """
    Safely decode a single token ID to its string representation.
    """
    try:
        if hasattr(tokenizer, "vocab") and tokenizer.vocab.is_special(token_id):
            return tokenizer.vocab.get_special_token_str(token_id) or f"<special_{token_id}>"
        return tokenizer.decode([token_id], skip_special_tokens=False)
    except Exception:
        return f"<invalid_token_{token_id}>"


def represent_token_string(token_str: str) -> str:
    """
    Safely represent token text strings in JSON/diagnostic outputs.
    Preserves exact string content while remaining clean and unambiguous.
    """
    if token_str is None:
        return "<none>"
    return token_str


def verify_decode_roundtrip(tokenizer: Any, prompt: str) -> Tuple[bool, List[int], str]:
    """
    Verify prompt tokenization round-trip decoding.
    
    1. Encode prompt -> prompt_ids
    2. Decode prompt_ids -> decoded_prompt
    3. Compare prompt == decoded_prompt
    
    Returns:
        Tuple of (roundtrip_success: bool, prompt_ids: List[int], decoded_prompt: str)
    """
    prompt_ids = tokenizer.encode(prompt, allowed_special=True)
    if not prompt_ids:
        prompt_ids = [tokenizer.vocab._special_token_to_id.get("<eos>", 3)]

    decoded_prompt = tokenizer.decode(prompt_ids, skip_special_tokens=False)
    success = (prompt == decoded_prompt)
    return success, prompt_ids, decoded_prompt
