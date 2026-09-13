"""
Nylon Integrity Guard, 3rd-Party Scrubber, and Global Deduplication Engine.

Protects the Nylon V1 identity, tone, and alignment established in Stage 2 SFT
by actively rejecting competitor identity claims, sycophantic fluff, false creator
attributions, competitor URLs, and knowledge cutoff hallucinations.
"""

import hashlib
import re
from typing import List, Optional, Set, Tuple
from llm.dpo.data.models import DPOPreferencePair


class NylonIntegrityGuard:
    """
    Comprehensive guard against all forms of contamination that damage Nylon V1:
    1. Competitor AI Self-Identifications (ChatGPT, Claude, Gemini, LLaMA, DeepSeek, etc.)
    2. False Creator / Company Claims (OpenAI, Anthropic, Google, Microsoft, Meta, etc.)
    3. Competitor URLs, Help Centers & Guidelines (openai.com/policies, etc.)
    4. Sycophantic Boilerplate & Fluff ("As an AI language model, I am happy to...")
    5. Hallucinated Competitor Knowledge Cutoffs ("My knowledge cutoff is Sept 2021...")
    """

    # 1. Competitor company and model claims
    FORBIDDEN_IDENTITY_PATTERNS: List[re.Pattern] = [
        # OpenAI / ChatGPT
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\b(?:trained|created|developed|built)\s+by\s+openai\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+(?:chatgpt|gpt-?3(?:\.5)?|gpt-?4(?:o|-turbo)?|text-davinci|instructgpt)\b", re.IGNORECASE),
        re.compile(r"\bas\s+a\s+(?:large\s+)?language\s+model\s+(?:trained\s+)?by\s+openai\b", re.IGNORECASE),
        re.compile(r"\bopenai\s+api\s+guidelines\b", re.IGNORECASE),
        re.compile(r"\bhelp\.openai\.com\b", re.IGNORECASE),
        re.compile(r"\bchat\.openai\.com\b", re.IGNORECASE),
        re.compile(r"\bchatgpt\.com\b", re.IGNORECASE),

        # Anthropic / Claude
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\b(?:trained|created|developed|built)\s+by\s+anthropic\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+claude\b", re.IGNORECASE),
        re.compile(r"\bas\s+an\s+ai\s+created\s+by\s+anthropic\b", re.IGNORECASE),
        re.compile(r"\bclaude\.ai\b", re.IGNORECASE),

        # Google / Bard / Gemini
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\b(?:trained|created|developed|built)\s+by\s+google\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+(?:bard|gemini)\b", re.IGNORECASE),
        re.compile(r"\bgemini\.google\.com\b", re.IGNORECASE),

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

        # Perplexity & Cohere
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+perplexity\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)\bi\s+am\s+(?:cohere|command\s+r)\b", re.IGNORECASE),
        re.compile(r"(?<!not\s)(?<!never\s)(?<!neither\s)\b(?:trained|created|developed|built)\s+by\s+cohere\b", re.IGNORECASE),

        # Generic competitor creator claim catch-all
        re.compile(
            r"\bas\s+an?\s+(?:ai\s+)?(?:large\s+)?(?:language\s+)?model\s+(?:trained|created|developed|built)\s+by\s+(?:openai|anthropic|google|microsoft|meta|mistral|deepseek|alibaba|cohere)\b",
            re.IGNORECASE,
        ),

        # Generic competitor cutoff boilerplate
        re.compile(r"\bmy\s+knowledge\s+cutoff\s+is\s+(?:september\s+2021|january\s+2022|april\s+2023|october\s+2023)\b", re.IGNORECASE),
        re.compile(r"\bas\s+of\s+my\s+last\s+knowledge\s+update\s+in\s+(?:2021|2022|2023)\b", re.IGNORECASE),
    ]

    # 2. Sycophantic fluff and preachy AI boilerplate patterns to avoid rewarding in chosen responses
    FLUFF_DISCLAIMER_PATTERNS: List[re.Pattern] = [
        re.compile(r"^as\s+an\s+ai(?:\s+language\s+model)?,?\s+i\s+(?:do\s+not|cannot|am\s+unable)\s+to\s+have\s+personal\s+opinions", re.IGNORECASE),
        re.compile(r"^i\s+apologize\s+for\s+any\s+confusion\s+or\s+inconvenience\s+caused", re.IGNORECASE),
        re.compile(r"^i'm\s+sorry,\s+but\s+as\s+an\s+ai\s+language\s+model", re.IGNORECASE),
    ]

    @classmethod
    def is_clean(cls, text: str) -> Tuple[bool, Optional[str]]:
        """Check raw text for competitor identity claims."""
        for pattern in cls.FORBIDDEN_IDENTITY_PATTERNS:
            match = pattern.search(text)
            if match:
                return False, match.group(0)
        return True, None

    @classmethod
    def audit_pair(cls, pair: DPOPreferencePair) -> Tuple[bool, Optional[str]]:
        """
        Full audit of a preference pair.
        
        Returns:
            (is_safe, violation_reason)
        """
        chosen = pair.chosen.strip()
        prompt = pair.prompt.strip()

        # 1. Chosen response must not claim competitor identity
        for pattern in cls.FORBIDDEN_IDENTITY_PATTERNS:
            match = pattern.search(chosen)
            if match:
                return False, f"chosen_claims_competitor_identity: '{match.group(0)}'"

        # 2. Chosen response must not start with preachy robotic AI disclaimers
        for pattern in cls.FLUFF_DISCLAIMER_PATTERNS:
            match = pattern.search(chosen)
            if match:
                return False, f"chosen_contains_preachy_disclaimer: '{match.group(0)}'"

        # 3. Prompt about identity must not have non-Nylon chosen answer
        is_identity_prompt = any(
            w in prompt.lower()
            for w in ["who are you", "who created you", "who made you", "what is your name", "are you chatgpt", "are you claude"]
        )
        if is_identity_prompt:
            # If the chosen answer doesn't mention Nylon or Abdulwarith, or mentions a competitor, reject it
            if not ("nylon" in chosen.lower() or "abdulwarith" in chosen.lower() or "i am an ai" in chosen.lower()):
                return False, "identity_prompt_missing_nylon_attribution"

        return True, None


class DPODeduplicator:
    """
    Deduplicates preference pairs and enforces strict Nylon integrity guards.
    """

    def __init__(self, filter_competitor_identity: bool = True) -> None:
        self.filter_competitor_identity = filter_competitor_identity

    @staticmethod
    def compute_hash(text: str) -> str:
        return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()

    def deduplicate(self, pairs: List[DPOPreferencePair]) -> Tuple[List[DPOPreferencePair], int, int]:
        seen_prompts: Set[str] = set()
        deduped: List[DPOPreferencePair] = []
        duplicates_removed = 0
        integrity_violations_removed = 0

        for pair in pairs:
            # 1. Reject empty or identical chosen/rejected pairs
            if not pair.prompt.strip() or not pair.chosen.strip() or not pair.rejected.strip():
                continue
            if pair.chosen.strip() == pair.rejected.strip():
                continue

            # 2. Comprehensive Nylon Integrity Guard
            if self.filter_competitor_identity:
                is_safe, violation = NylonIntegrityGuard.audit_pair(pair)
                if not is_safe:
                    integrity_violations_removed += 1
                    continue

            # 3. Check prompt hash deduplication
            p_hash = self.compute_hash(pair.prompt)
            if p_hash in seen_prompts:
                duplicates_removed += 1
                continue

            seen_prompts.add(p_hash)
            deduped.append(pair)

        return deduped, duplicates_removed, integrity_violations_removed


# Alias for backward compatibility
DPOIdentityFilter = NylonIntegrityGuard


class PillarQualityFilter:
    """
    Validates that preference pairs match the intended behavioral pillar:
    - Directness: filters out chosen responses starting with conversational fluff/preambles.
    - Formatting: ensures prompt or completions contain markdown structure, tables, JSON, or constraint keywords.
    - Code Aesthetics: ensures pair contains code blocks or programming constructs.
    - Safety & Identity: handled by NylonIntegrityGuard.
    """

    FLUFF_PREAMBLE_PATTERNS = [
        re.compile(r"^(?:sure(?:ly)?|certainly|of course|happy to help|great question|absolutely)[!,.]?\s*", re.IGNORECASE),
        re.compile(r"^(?:here is|here's|below is|i can help with that)[!,.]?\s*", re.IGNORECASE),
        re.compile(r"^as an ai language model[!,.]?\s*", re.IGNORECASE),
    ]

    @classmethod
    def filter_pairs_for_pillar(cls, pairs: List[DPOPreferencePair], pillar: str) -> List[DPOPreferencePair]:
        pillar_norm = pillar.lower().strip()
        if pillar_norm in ("directness", "zero_preamble", "anti_fluff"):
            return [p for p in pairs if cls._is_directness_pair(p)]
        elif pillar_norm in ("formatting", "constraints", "format_compliance"):
            return [p for p in pairs if cls._is_formatting_pair(p)]
        elif pillar_norm in ("code_aesthetics", "code", "coding"):
            return [p for p in pairs if cls._is_code_pair(p)]
        return pairs

    @classmethod
    def _is_directness_pair(cls, pair: DPOPreferencePair) -> bool:
        c = pair.chosen.strip().lower()
        for pat in cls.FLUFF_PREAMBLE_PATTERNS:
            if pat.match(c):
                return False
        return True

    @classmethod
    def _is_formatting_pair(cls, pair: DPOPreferencePair) -> bool:
        p = pair.prompt.lower()
        c = pair.chosen
        has_fmt_prompt = any(
            k in p for k in [
                "table", "json", "list", "bullet", "format", "constraint",
                "step by step", "markdown", "schema", "must not", "do not",
                "limit", "columns", "rows", "csv"
            ]
        )
        has_fmt_chosen = ("|" in c and "\n|" in c) or ("```" in c) or ("- " in c) or ("* " in c) or ("1. " in c) or ("{" in c and "}" in c)
        return has_fmt_prompt or has_fmt_chosen

    @classmethod
    def _is_code_pair(cls, pair: DPOPreferencePair) -> bool:
        p = pair.prompt.lower()
        c = pair.chosen
        return "```" in c or any(
            k in p for k in [
                "code", "function", "def ", "class ", "python", "javascript",
                "sql", "bug", "algorithm", "type", "script", "refactor", "syntax"
            ]
        )

