"""
Unit tests for Conservative Boilerplate Normalization & Natural Conversation Preservation.
"""

from llm.sft.data.config import NormalizeConfig
from llm.sft.data.quality.fluff_filter import FluffFilter


def test_fluff_filter_preserves_natural_conversation():
    cfg = NormalizeConfig(remove_redundant_boilerplate=True, preserve_natural_conversation=True)

    # 1. Natural openers should NOT be stripped
    text_natural_1 = "Sure, here's how you can implement a LRU cache in Python:\n\n```python\nclass LRUCache: pass\n```"
    cleaned_1, mod_1 = FluffFilter.clean_response(text_natural_1, config=cfg)
    assert cleaned_1.startswith("Sure, here's how")

    text_natural_2 = "Certainly! Let's examine this problem step-by-step."
    cleaned_2, mod_2 = FluffFilter.clean_response(text_natural_2, config=cfg)
    assert cleaned_2.startswith("Certainly! Let's examine")

    # 2. Robotic AI disclaimers MUST be stripped
    text_robotic = "As an AI language model, here is the solution to your question."
    cleaned_robotic, mod_robotic = FluffFilter.clean_response(text_robotic, config=cfg)
    assert not cleaned_robotic.startswith("As an AI")
    assert cleaned_robotic == "here is the solution to your question."

    # 3. Trailing repetitive disclaimers stripped
    text_outro = "The answer is 42. Feel free to ask if you need further assistance!"
    cleaned_outro, mod_outro = FluffFilter.clean_response(text_outro, config=cfg)
    assert cleaned_outro == "The answer is 42."
