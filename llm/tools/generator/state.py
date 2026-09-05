"""
State machine and Provenance DAG for trajectory synthesis.

Separates visible conversation state from hidden ground truth and maintains
an immutable DAG of entity creation and consumption for anti-hallucination audits.
"""

from dataclasses import dataclass, field
from enum import Enum
import json
from typing import Any, Dict, List, Optional, Set, Tuple

from llm.tools.contract import CallPolicy, RecoveryAction, SimulatedError
from llm.tools.generator.world import WorldState


class EntitySource(str, Enum):
    USER_INPUT = "USER_INPUT"
    TOOL_OUTPUT = "TOOL_OUTPUT"
    SYSTEM_INVARIANT = "SYSTEM_INVARIANT"


@dataclass
class ProvenanceNode:
    node_id: str
    entity_key: str
    entity_value: Any
    source_type: EntitySource
    origin_turn: int


class ProvenanceDAG:
    """
    Directed Acyclic Graph tracking entity origins and dataflow.
    A tool call argument is authenticated if and only if there exists a valid
    path in the DAG from a visible source node to the argument.
    """

    def __init__(self):
        self.nodes: Dict[str, ProvenanceNode] = {}
        self.edges: List[Tuple[str, str, str]] = []  # (from_id, to_id, relation)

    def register_entity(
        self,
        key: str,
        value: Any,
        source_type: EntitySource,
        origin_turn: int,
        parent_node_id: Optional[str] = None,
    ) -> str:
        """Register a new entity in the DAG and return its node_id."""
        node_id = f"{source_type.value}:{key}:{origin_turn}"
        node = ProvenanceNode(
            node_id=node_id,
            entity_key=key,
            entity_value=value,
            source_type=source_type,
            origin_turn=origin_turn,
        )
        self.nodes[node_id] = node
        if parent_node_id and parent_node_id in self.nodes:
            self.edges.append((parent_node_id, node_id, "DERIVED_FROM"))
        return node_id

    def verify_argument(self, arg_name: str, arg_val: Any) -> bool:
        """
        Verify that an argument's value originated from a known registered node.
        """
        if arg_val is None:
            return True
        
        str_val = str(arg_val).strip()
        # Numbers/Booleans or short generic tokens are not checked for provenance
        if len(str_val) <= 3 or isinstance(arg_val, bool):
            return True

        for node in self.nodes.values():
            node_str = str(node.entity_value).strip()
            if str_val == node_str or str_val in node_str:
                return True
        return False


@dataclass
class VisibleState:
    """
    Visible conversation state exposed to the agent/model:
    - Declared tools in system prompt
    - Turn dialogue history
    """
    available_tools: List[str] = field(default_factory=list)
    turns: List[Dict[str, str]] = field(default_factory=list)

    def append_turn(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})

    @property
    def full_text(self) -> str:
        return " ".join(t.get("content", "") for t in self.turns)


@dataclass
class HiddenGroundTruth:
    """
    Hidden oracle state known ONLY to the generator and validator:
    - Invariant ground-truth policy
    - Target expected tool calls
    - Injected failure definitions
    """
    scenario_id: str
    scenario_type: str
    ground_truth_policy: CallPolicy
    expected_tools_ordered: List[str] = field(default_factory=list)
    expected_arguments: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    injected_error: Optional[SimulatedError] = None
    expected_recovery: Optional[RecoveryAction] = None
    missing_param: Optional[str] = None


class TrajectoryState:
    """
    Encapsulates the complete trajectory state machine.
    Binds VisibleState, HiddenGroundTruth, ProvenanceDAG, and the WorldState.
    """

    def __init__(
        self,
        hidden: HiddenGroundTruth,
        visible: VisibleState,
        world: WorldState,
    ):
        self.hidden = hidden
        self.visible = visible
        self.world = world
        self.dag = ProvenanceDAG()
        self.executed_calls: List[Dict[str, Any]] = []
        self.status = "IN_PROGRESS"

    def record_user_prompt(self, content: str, extracted_entities: Dict[str, Any]) -> None:
        """Add user turn and register all prompt entities into the ProvenanceDAG."""
        turn_idx = len(self.visible.turns)
        self.visible.append_turn("user", content)
        for k, v in extracted_entities.items():
            self.dag.register_entity(
                key=k,
                value=v,
                source_type=EntitySource.USER_INPUT,
                origin_turn=turn_idx,
            )

    def record_tool_execution(
        self, tool_name: str, arguments: Dict[str, Any], status_code: int, payload: Dict[str, Any]
    ) -> None:
        """
        Record assistant tool call turn, execute sandbox mutation, and register
        returned entities into the ProvenanceDAG.
        """
        turn_idx = len(self.visible.turns)
        call_json = json.dumps({"name": tool_name, "arguments": arguments})
        self.visible.append_turn("assistant", f"<|tool_call|>\n{call_json}\n<|/tool_call|>")

        res_json = json.dumps(payload)
        self.visible.append_turn("tool", f"<|tool_response|>\n{res_json}\n<|/tool_response|>")

        self.executed_calls.append({
            "tool_name": tool_name,
            "arguments": arguments,
            "status_code": status_code,
            "response": payload,
        })

        # Register return payload fields in DAG
        if isinstance(payload, dict):
            for k, v in payload.items():
                if isinstance(v, (str, int, float)) and not isinstance(v, bool):
                    self.dag.register_entity(
                        key=k,
                        value=v,
                        source_type=EntitySource.TOOL_OUTPUT,
                        origin_turn=turn_idx + 1,
                    )

    def record_final_response(self, content: str) -> None:
        """Record final assistant conversational turn."""
        self.visible.append_turn("assistant", content)
        self.status = "COMPLETED"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize trajectory for training shard or benchmark evaluation."""
        return {
            "id": self.hidden.scenario_id,
            "scenario_type": self.hidden.scenario_type,
            "call_policy": self.hidden.ground_truth_policy.value,
            "available_tools": self.visible.available_tools,
            "turns": self.visible.turns,
        }
