"""
Alpaca Schema Source Adapter.

Handles datasets with:
- instruction / input / output
- prompt / response
- problem / solution (e.g. NuminaMath)
- question / response (e.g. OpenOrca)
"""

from typing import Any, Dict, List, Optional
from llm.sft.data.adapters.base import BaseSourceAdapter
from llm.sft.data.models import SFTSample, SFTMessage, PillarType


class AlpacaAdapter(BaseSourceAdapter):
    """Adapter for Alpaca-style instruction/input/output schemas."""

    adapter_name = "alpaca"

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

        # Resolve instruction / user prompt
        instruction = (
            raw_record.get("instruction")
            or raw_record.get("problem")
            or raw_record.get("question")
            or raw_record.get("prompt")
            or ""
        ).strip()

        inp = (raw_record.get("input") or "").strip()
        system_prompt = (raw_record.get("system_prompt") or "").strip()

        # Resolve assistant response / solution
        output = (
            raw_record.get("output")
            or raw_record.get("solution")
            or raw_record.get("response")
            or raw_record.get("answer")
            or ""
        ).strip()

        if not instruction or not output:
            return None

        # Build full user turn
        if inp:
            user_content = f"{instruction}\n\n### Input:\n{inp}"
        else:
            user_content = instruction

        messages: List[SFTMessage] = []
        if system_prompt:
            messages.append(SFTMessage(role="system", content=system_prompt))
        messages.append(SFTMessage(role="user", content=user_content))
        messages.append(SFTMessage(role="assistant", content=output))

        source_id = str(raw_record.get("id") or raw_record.get("sample_id") or raw_record.get("idx") or hash(instruction))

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
