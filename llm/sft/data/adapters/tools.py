"""
Tool & Function Calling Source Adapter.

Specialized adapter for tool/function calling datasets:
- output/custom_tools/anneal.jsonl (7 scenarios: single_call, parallel_calls, failure_recovery,
  sequential_chain, clarification, hard_negative, interactive_dialogue)
- Glaive Function Calling v2 & Hermes Function Calling
- Preserves <|tool_call|> and <|tool_response|> special tokens
"""

from typing import Any, Dict, List, Optional
from llm.sft.data.adapters.base import BaseSourceAdapter
from llm.sft.data.models import SFTSample, SFTMessage, PillarType, RoleType


class ToolCallingAdapter(BaseSourceAdapter):
    """Adapter for tool and function-calling conversation trajectories."""

    adapter_name = "tool_calling"

    VALID_ROLES = {"system", "user", "assistant", "tool"}

    def adapt_record(
        self,
        raw_record: Dict[str, Any],
        source_name: str,
        pillar: PillarType = "tools",
        capabilities: Optional[List[str]] = None,
        source_dataset: str = "",
        dataset_revision: str = "main",
        config_hash: str = "",
    ) -> Optional[SFTSample]:
        if not isinstance(raw_record, dict):
            return None

        # Check for turns (custom_tools format) or messages
        raw_msgs = raw_record.get("turns") or raw_record.get("messages")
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
            elif role in ("function", "tool_response"):
                role = "tool"

            if role not in self.VALID_ROLES:
                continue

            messages.append(SFTMessage(role=role, content=content))

        has_user = any(m.role == "user" for m in messages)
        has_asst = any(m.role == "assistant" for m in messages)
        if not has_user or not has_asst:
            return None

        # Collect scenario capabilities
        caps = list(capabilities or [])
        scenario = raw_record.get("scenario_type")
        if scenario and scenario not in caps:
            caps.append(str(scenario))

        call_policy = raw_record.get("call_policy")
        if call_policy and call_policy not in caps:
            caps.append(f"policy:{call_policy}")

        source_id = str(
            raw_record.get("id")
            or raw_record.get("sample_id")
            or raw_record.get("idx")
            or hash(str(messages))
        )

        return SFTSample.create(
            source_name=source_name,
            source_id=source_id,
            pillar="tools",
            messages=messages,
            capabilities=caps,
            source_dataset=source_dataset or "output/custom_tools",
            dataset_revision=dataset_revision,
            adapter_name=self.adapter_name,
            config_hash=config_hash,
        )
