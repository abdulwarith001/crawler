"""
Tool & Function Calling Source Adapter.

Specialized adapter for tool/function calling datasets:
- output/custom_tools/anneal.jsonl (7 scenarios: single_call, parallel_calls, failure_recovery,
  sequential_chain, clarification, hard_negative, interactive_dialogue)
- Glaive Function Calling v2 & Hermes Function Calling
- Preserves <|tool_call|> and <|tool_response|> special tokens
"""

import json
from typing import Any, Dict, List, Optional
from llm.sft.data.adapters.base import BaseSourceAdapter
from llm.sft.data.models import SFTSample, SFTMessage, PillarType, RoleType
from llm.tools.library import TOOL_REGISTRY


class ToolCallingAdapter(BaseSourceAdapter):
    """Adapter for tool and function-calling conversation trajectories."""

    adapter_name = "tool_calling"

    VALID_ROLES = {"system", "user", "assistant", "tool"}

    @staticmethod
    def _build_tool_system_prompt(available_tools: Any) -> Optional[str]:
        """Serialize available tool schemas into the canonical Nylon system prompt."""
        if not isinstance(available_tools, list) or not available_tools:
            return None
        tool_schemas: List[Dict[str, Any]] = []
        for entry in available_tools:
            if isinstance(entry, str) and entry in TOOL_REGISTRY:
                tc = TOOL_REGISTRY[entry]
                tool_schemas.append({
                    "name": tc.name,
                    "description": tc.description,
                    "parameters": tc.parameters,
                })
            elif isinstance(entry, dict):
                tool_schemas.append(entry)
        if not tool_schemas:
            return None
        tool_desc = json.dumps(tool_schemas, indent=2)
        return (
            f"You are Nylon, a reliable AI execution assistant with access to the following tools:\n"
            f"{tool_desc}\n"
            f"To call a tool, format your call exactly as:\n"
            f"<|tool_call|>\n"
            f"{{\"name\": \"tool_name\", \"arguments\": {{...}}}}\n"
            f"<|/tool_call|>"
        )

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
            elif role in ("gpt", "bot", "tool_call"):
                if role == "tool_call" and "<|tool_call|>" not in content:
                    content = f"<|tool_call|>\n{content}\n<|/tool_call|>"
                role = "assistant"
            elif role in ("function", "tool_response", "tool_result"):
                if "<|tool_response|>" not in content:
                    content = f"<|tool_response|>\n{content}\n<|/tool_response|>"
                role = "tool"

            if role not in self.VALID_ROLES:
                continue

            messages.append(SFTMessage(role=role, content=content))

        # Inject system prompt declaring available tool JSON schemas when absent
        has_system = any(m.role == "system" for m in messages)
        if not has_system:
            sys_prompt = self._build_tool_system_prompt(raw_record.get("available_tools"))
            if sys_prompt:
                messages.insert(0, SFTMessage(role="system", content=sys_prompt))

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
            or raw_record.get("scenario_id")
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
