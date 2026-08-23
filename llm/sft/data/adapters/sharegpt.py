"""
ShareGPT Schema Source Adapter.

Handles datasets with multi-turn 'conversations' lists:
- {"from": "human" | "gpt" | "system", "value": "..."}
- {"sender": "user" | "bot", "text": "..."}
"""

from typing import Any, Dict, List, Optional
from llm.sft.data.adapters.base import BaseSourceAdapter
from llm.sft.data.models import SFTSample, SFTMessage, PillarType, RoleType


class ShareGPTAdapter(BaseSourceAdapter):
    """Adapter for ShareGPT multi-turn dialogue schemas."""

    adapter_name = "sharegpt"

    ROLE_MAP = {
        "human": "user",
        "user": "user",
        "user_prompt": "user",
        "gpt": "assistant",
        "assistant": "assistant",
        "bot": "assistant",
        "system": "system",
    }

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

        convs = raw_record.get("conversations") or raw_record.get("dialogue") or []
        if not isinstance(convs, list) or len(convs) < 2:
            return None

        messages: List[SFTMessage] = []
        for turn in convs:
            if not isinstance(turn, dict):
                continue
            sender = (turn.get("from") or turn.get("sender") or turn.get("role") or "").lower().strip()
            content = (turn.get("value") or turn.get("text") or turn.get("content") or "").strip()

            if not content:
                continue

            mapped_role: Optional[RoleType] = self.ROLE_MAP.get(sender)
            if not mapped_role:
                continue

            messages.append(SFTMessage(role=mapped_role, content=content))

        # Validate message structure: must contain at least one user and one assistant turn
        has_user = any(m.role == "user" for m in messages)
        has_asst = any(m.role == "assistant" for m in messages)
        if not has_user or not has_asst:
            return None

        source_id = str(raw_record.get("id") or raw_record.get("conversation_id") or raw_record.get("idx") or hash(str(messages)))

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
