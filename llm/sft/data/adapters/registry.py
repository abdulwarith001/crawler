"""
Adapter Registry and Factory for the SFT Data Platform.
"""

from typing import Dict, Type
from llm.sft.data.adapters.base import BaseSourceAdapter
from llm.sft.data.adapters.alpaca import AlpacaAdapter
from llm.sft.data.adapters.sharegpt import ShareGPTAdapter
from llm.sft.data.adapters.messages import MessagesAdapter
from llm.sft.data.adapters.tools import ToolCallingAdapter


_ADAPTER_REGISTRY: Dict[str, Type[BaseSourceAdapter]] = {
    "alpaca": AlpacaAdapter,
    "sharegpt": ShareGPTAdapter,
    "messages": MessagesAdapter,
    "tool_calling": ToolCallingAdapter,
    "tools": ToolCallingAdapter,
}


def register_adapter(name: str, adapter_cls: Type[BaseSourceAdapter]) -> None:
    """Register a new source adapter class."""
    _ADAPTER_REGISTRY[name.lower().strip()] = adapter_cls


def get_adapter(name: str) -> BaseSourceAdapter:
    """Factory lookup for an instantiated source adapter."""
    clean_name = name.lower().strip()
    if clean_name not in _ADAPTER_REGISTRY:
        raise ValueError(f"Unknown SFT source adapter: '{name}'. Available: {list(_ADAPTER_REGISTRY.keys())}")
    return _ADAPTER_REGISTRY[clean_name]()
