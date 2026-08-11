"""
SlimOrca Dataset Adapter.
"""

from typing import Any, Dict, List, Optional
from .base import BaseAdapter


class SlimOrcaAdapter(BaseAdapter):
    """
    Adapter for SlimOrca / OpenOrca dataset records.
    Native schema features 'conversations' with 'from' ('system', 'human', 'gpt') and 'value'.
    """

    ROLE_MAP = {
        "system": "system",
        "human": "user",
        "user": "user",
        "gpt": "assistant",
        "assistant": "assistant",
        "bot": "assistant",
    }

    def adapt(self, record: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
        if not isinstance(record, dict):
            return None

        convs = record.get("conversations") or record.get("messages")
        if not isinstance(convs, list) or len(convs) == 0:
            return None

        standardized: List[Dict[str, str]] = []

        for turn in convs:
            if not isinstance(turn, dict):
                continue

            raw_role = str(turn.get("from") or turn.get("role") or "").lower().strip()
            content = str(turn.get("value") or turn.get("content") or "").strip()

            mapped_role = self.ROLE_MAP.get(raw_role)
            if mapped_role and content:
                standardized.append({"role": mapped_role, "content": content})

        return standardized if standardized else None
