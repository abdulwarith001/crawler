"""
Exact Conversation and Prompt Deduplication.
"""

from typing import Dict, Optional, Tuple
from llm.sft.data.models import SFTSample


class ExactDeduplicator:
    """
    Tracks and eliminates exact full-conversation and prompt-level duplicate samples,
    preserving the provenance and origin of the initial occurrence.
    """

    def __init__(self) -> None:
        self.seen_conversation_hashes: Dict[str, Tuple[str, str, str]] = {}  # hash -> (sample_id, source, pillar)
        self.seen_prompt_hashes: Dict[str, Tuple[str, str, str]] = {}        # hash -> (sample_id, source, pillar)
        self.seen_ids: Dict[str, Tuple[str, str]] = {}                       # id -> (source, pillar)

    def is_duplicate(self, sample: SFTSample, check_prompt: bool = True) -> Tuple[bool, Optional[str]]:
        """
        Check if sample is an exact duplicate and return original sample provenance if so.
        """
        if sample.id in self.seen_ids:
            src, p = self.seen_ids[sample.id]
            return True, f"exact_id_duplicate_of_{sample.id}_{p}"

        if sample.conversation_hash in self.seen_conversation_hashes:
            orig_id, orig_src, orig_pillar = self.seen_conversation_hashes[sample.conversation_hash]
            return True, f"exact_conversation_duplicate_of_{orig_id}_in_{orig_pillar}"

        if check_prompt and sample.prompt_hash in self.seen_prompt_hashes:
            orig_id, orig_src, orig_pillar = self.seen_prompt_hashes[sample.prompt_hash]
            return True, f"exact_prompt_duplicate_of_{orig_id}_in_{orig_pillar}"

        return False, None

    def add(self, sample: SFTSample) -> None:
        """Register sample in hash index."""
        meta = (sample.id, sample.provenance.source_name, sample.pillar)
        self.seen_ids[sample.id] = (sample.provenance.source_name, sample.pillar)
        self.seen_conversation_hashes[sample.conversation_hash] = meta
        self.seen_prompt_hashes[sample.prompt_hash] = meta
