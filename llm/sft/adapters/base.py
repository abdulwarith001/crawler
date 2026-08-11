"""
Base Dataset Adapter Module.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseAdapter(ABC):
    """
    Abstract Base Class for dataset schema adapters.
    Converts native raw dataset records into standardized role/content dict lists:
    [
        {"role": "system", "content": "..."}, # Optional
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
    ]
    """

    @abstractmethod
    def adapt(self, record: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
        """
        Convert a raw dataset record into a standardized conversation list.
        
        Args:
            record: Raw record dictionary from dataset.
            
        Returns:
            Standardized list of role/content dicts, or None if invalid.
        """
        pass
