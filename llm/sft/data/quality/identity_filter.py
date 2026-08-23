"""
Strict 3rd-Party AI Identity Scrubber & Leakage Detector.

Prevents external company and model identities (OpenAI, ChatGPT, Anthropic, Claude,
Google Bard/Gemini, Microsoft Copilot, Meta LLaMA, Mistral, DeepSeek, Qwen, Perplexity, Cohere)
from leaking into the SFT training corpus.
"""

import re
from typing import List, Optional, Tuple


class IdentityFilter:
    """
    Strictly filters out samples containing 3rd-party AI identities, proprietary disclaimers,
    or competitor model self-identifications in assistant responses.
    """

    # Comprehensive regex patterns matching 3rd-party model/company self-identifications
    FORBIDDEN_IDENTITY_PATTERNS: List[re.Pattern] = [
        # OpenAI / ChatGPT (match affirmative claims, exclude explicit negations like "not created by OpenAI")
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\b(?:trained|created|developed|built)\s+by\s+openai\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+(?:chatgpt|gpt-?3(?:\.5)?|gpt-?4(?:o|-turbo)?|text-davinci|instructgpt)\b", re.IGNORECASE),
        re.compile(r"\bas\s+a\s+(?:large\s+)?language\s+model\s+(?:trained\s+)?by\s+openai\b", re.IGNORECASE),
        re.compile(r"\bopenai\s+api\s+guidelines\b", re.IGNORECASE),

        # Anthropic / Claude
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\b(?:trained|created|developed|built)\s+by\s+anthropic\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+claude\b", re.IGNORECASE),
        re.compile(r"\bas\s+an\s+ai\s+created\s+by\s+anthropic\b", re.IGNORECASE),

        # Google / Bard / Gemini
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\b(?:trained|created|developed|built)\s+by\s+google\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+(?:bard|gemini)\b", re.IGNORECASE),

        # Microsoft / Copilot / Bing
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+(?:bing\s+chat|microsoft\s+copilot|sydney)\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\bdeveloped\s+by\s+microsoft\b", re.IGNORECASE),

        # Meta / LLaMA
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+llama\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\bdeveloped\s+by\s+meta\b", re.IGNORECASE),

        # Mistral / Mixtral
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+(?:mistral|mixtral)\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\b(?:trained|created|developed|built)\s+by\s+mistral\b", re.IGNORECASE),

        # DeepSeek
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+deepseek\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\b(?:trained|created|developed|built)\s+by\s+deepseek\b", re.IGNORECASE),

        # Qwen / Alibaba
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+qwen\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\b(?:trained|created|developed|built)\s+by\s+alibaba\b", re.IGNORECASE),

        # Perplexity
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+perplexity\b", re.IGNORECASE),

        # Cohere / Command R
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+(?:cohere|command\s+r)\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\b(?:trained|created|developed|built)\s+by\s+cohere\b", re.IGNORECASE),

        # Generic competitor creator claim catch-all
        re.compile(
            r"\bas\s+an?\s+(?:ai\s+)?(?:large\s+)?(?:language\s+)?model\s+(?:trained|created|developed|built)\s+by\s+(?:openai|anthropic|google|microsoft|meta|mistral|deepseek|alibaba|cohere)\b",
            re.IGNORECASE
        ),

        # Generic competitor cutoff boilerplate
        re.compile(r"\bmy\s+knowledge\s+cutoff\s+is\s+(?:september\s+2021|january\s+2022|april\s+2023|october\s+2023)\b", re.IGNORECASE),
        re.compile(r"\bas\s+of\s+my\s+last\s+knowledge\s+update\s+in\s+(?:2021|2022|2023)\b", re.IGNORECASE),
    ]

    @classmethod
    def check_text(cls, text: str) -> Tuple[bool, Optional[str]]:
        """
        Check if text contains forbidden 3rd-party AI identity markers.
        
        Returns:
            (is_clean, matched_pattern_description)
        """
        for pattern in cls.FORBIDDEN_IDENTITY_PATTERNS:
            match = pattern.search(text)
            if match:
                matched_str = match.group(0)
                return False, f"identity_leakage: '{matched_str}'"

        return True, None
