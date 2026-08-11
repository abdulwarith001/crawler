"""
MetaMathQA Dataset Adapter.
"""

from typing import Any, Dict, List, Optional
from .base import BaseAdapter


class MetaMathAdapter(BaseAdapter):
    """
    Adapter for MetaMathQA mathematical reasoning dataset records.
    Native schema features 'query'/'response' or 'question'/'answer'.
    """

    def adapt(self, record: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
        if not isinstance(record, dict):
            return None

        query = str(record.get("query") or record.get("question") or record.get("prompt") or "").strip()
        response = str(record.get("response") or record.get("answer") or record.get("output") or "").strip()
        system = str(record.get("system") or "").strip()

        if query and response:
            res = []
            if system:
                res.append({"role": "system", "content": system})
            res.append({"role": "user", "content": query})
            res.append({"role": "assistant", "content": response})
            return res

        return None
