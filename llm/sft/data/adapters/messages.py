"""
Messages (ChatML / OpenAI) Schema Source Adapter.

Handles datasets with:
- "messages": [{"role": "system" | "user" | "assistant", "content": "..."}]
- UltraChat, Magicoder (messages format), and standard SFT JSONL
"""

from typing import Any, Dict, List, Optional
from llm.sft.data.adapters.base import BaseSourceAdapter
from llm.sft.data.models import SFTSample, SFTMessage, PillarType, RoleType


class MessagesAdapter(BaseSourceAdapter):
    """Adapter for standard messages array schemas."""

    adapter_name = "messages"

    VALID_ROLES = {"system", "user", "assistant", "tool"}

    def adapt_record(
        self,
        raw_record: Dict[str, Any],
        source_name: str,
        pillar: PillarType,
        capabilities: Optional[List[str]] = None,
        source_dataset: str = "",
        dataset_revision: str = "main",
        config_hash: str = "",
    ) -> Optional[SFTSample]:
        if not isinstance(raw_record, dict):
            return None

        # Check for messages/turns key, or fallback to prompt/response
        raw_msgs = raw_record.get("messages") or raw_record.get("turns")
        if raw_msgs is None and "instruction" in raw_record and "response" in raw_record:
            raw_msgs = [
                {"role": "user", "content": raw_record["instruction"]},
                {"role": "assistant", "content": raw_record["response"]},
            ]

        if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
            return None

        messages: List[SFTMessage] = []
        for turn in raw_msgs:
            if not isinstance(turn, dict):
                continue
            role = (turn.get("role") or turn.get("from") or "").lower().strip()
            content = (turn.get("content") or turn.get("value") or turn.get("text") or "").strip()

            if not content:
                continue

            if role in ("human", "user_prompt"):
                role = "user"
            elif role in ("gpt", "bot"):
                role = "assistant"

            if role not in self.VALID_ROLES:
                continue

            messages.append(SFTMessage(role=role, content=content))

        has_user = any(m.role == "user" for m in messages)
        has_asst = any(m.role == "assistant" for m in messages)
        if not has_user or not has_asst:
            return None

        source_id = str(raw_record.get("id") or raw_record.get("idx") or raw_record.get("prompt_id") or hash(str(messages)))

        return SFTSample.create(
            source_name=source_name,
            source_id=source_id,
            pillar=pillar,
            messages=messages,
            capabilities=capabilities,
            source_dataset=source_dataset,
            dataset_revision=dataset_revision,
            adapter_name=self.adapter_name,
            config_hash=config_hash,
        )
