"""
OpenAssistant (OASST2) Dataset Adapter.
"""

from typing import Any, Dict, List, Optional
from .base import BaseAdapter


class OASSTAdapter(BaseAdapter):
    """
    Adapter for OpenAssistant (OASST / OASST2) dataset records.
    Handles 'messages', 'events', or 'text'/'role' ('prompter', 'assistant') structures.
    """

    ROLE_MAP = {
        "prompter": "user",
        "user": "user",
        "human": "user",
        "assistant": "assistant",
        "gpt": "assistant",
        "system": "system",
    }

    def adapt(self, record: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
        if not isinstance(record, dict):
            return None

        # Schema 1: messages or conversation list
        msgs = record.get("messages") or record.get("conversation") or record.get("events")
        if isinstance(msgs, list) and len(msgs) > 0:
            standardized: List[Dict[str, str]] = []
            for item in msgs:
                if isinstance(item, dict):
                    raw_role = str(item.get("role") or item.get("from") or "").lower().strip()
                    content = str(item.get("content") or item.get("text") or item.get("value") or "").strip()
                    role = self.ROLE_MAP.get(raw_role)
                    if role and content:
                        standardized.append({"role": role, "content": content})
            if standardized:
                return standardized

        # Schema 2: single turn prompt/response
        prompt = str(record.get("text") or record.get("instruction") or record.get("prompt") or "").strip()
        response = str(record.get("response") or record.get("output") or "").strip()
        role = str(record.get("role", "")).lower().strip()

        if prompt and response:
            return [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ]

        return None
