"""
UltraChat Dataset Adapter.
"""

from typing import Any, Dict, List, Optional
from .base import BaseAdapter


class UltraChatAdapter(BaseAdapter):
    """
    Adapter for UltraChat dataset records.
    Native schema usually features a 'messages' list or 'data' list.
    """

    def adapt(self, record: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
        if not isinstance(record, dict):
            return None

        raw_messages = record.get("messages") or record.get("data") or record.get("dialogue")
        if not isinstance(raw_messages, list) or len(raw_messages) == 0:
            return None

        standardized: List[Dict[str, str]] = []

        for item in raw_messages:
            if isinstance(item, dict):
                role = str(item.get("role", "")).lower().strip()
                content = str(item.get("content", "")).strip()

                # Map alternative key names
                if not role:
                    if "user" in item:
                        role, content = "user", str(item["user"]).strip()
                    elif "assistant" in item:
                        role, content = "assistant", str(item["assistant"]).strip()
                    elif "system" in item:
                        role, content = "system", str(item["system"]).strip()

                if role in ("system", "user", "assistant") and content:
                    standardized.append({"role": role, "content": content})
            elif isinstance(item, str) and item.strip():
                # Alternating string dialogue
                role = "user" if len(standardized) % 2 == 0 else "assistant"
                standardized.append({"role": role, "content": item.strip()})

        return standardized if standardized else None
