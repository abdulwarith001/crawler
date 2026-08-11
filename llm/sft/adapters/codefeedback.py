"""
CodeFeedback Dataset Adapter.
"""

from typing import Any, Dict, List, Optional
from .base import BaseAdapter


class CodeFeedbackAdapter(BaseAdapter):
    """
    Adapter for CodeFeedback / technical coding dataset records.
    Handles 'messages', 'query'/'answer', or 'instruction'/'output' formats.
    """

    def adapt(self, record: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
        if not isinstance(record, dict):
            return None

        # Format 1: messages list
        if "messages" in record and isinstance(record["messages"], list):
            standardized: List[Dict[str, str]] = []
            for item in record["messages"]:
                if isinstance(item, dict):
                    role = str(item.get("role", "")).lower().strip()
                    content = str(item.get("content", "")).strip()
                    if role in ("system", "user", "assistant") and content:
                        standardized.append({"role": role, "content": content})
            if standardized:
                return standardized

        # Format 2: query / answer or instruction / output
        query = str(record.get("query") or record.get("instruction") or record.get("prompt") or "").strip()
        answer = str(record.get("answer") or record.get("output") or record.get("response") or "").strip()
        system = str(record.get("system") or record.get("system_prompt") or "").strip()

        if query and answer:
            res = []
            if system:
                res.append({"role": "system", "content": system})
            res.append({"role": "user", "content": query})
            res.append({"role": "assistant", "content": answer})
            return res

        return None
