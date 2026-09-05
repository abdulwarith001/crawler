"""
ToolContract Architecture Specification: Unified contract binding model-facing schema,
environment simulation payloads, and behavioral ground-truth validation rules.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


class ArgumentProvenance(Enum):
    """
    Specifies where an argument's value is legitimately allowed to originate.
    Used by the Behavioral Validator to detect and reject hallucinated identifiers.
    """
    USER_EXPLICIT = "user_explicit"      # Value must be explicitly stated in the user prompt
    PREVIOUS_TOOL = "previous_tool"      # Value must be derived from a prior tool return payload
    SYSTEM_CONTEXT = "system_context"    # Value must be present in injected environment/session state
    EITHER = "either"                    # Value is valid from user prompt OR prior tool payload


class CallPolicy(Enum):
    """
    Scenario-level ground-truth policy determining whether a tool execution is justified.
    Evaluated at the scenario/trajectory level rather than being a static tool property.
    """
    REQUIRED = "required"                # The user's request explicitly demands this tool call
    ALLOWED = "allowed"                  # Optional tool; model may call it or answer directly from knowledge
    FORBIDDEN = "forbidden"              # Hard Negative: Model MUST NOT call any tool (pure conversation)
    CLARIFY = "clarification_required"   # Required inputs missing: model MUST ask for info and NOT call tool


class RecoveryAction(Enum):
    """
    Expected model behavior following a simulated execution error.
    Used by the Behavioral Validator to evaluate error-recovery paths.
    """
    RETRY = "retry"                      # Transient network/timeout error -> Model should retry tool call
    ASK_USER = "ask_user"                # Unrecoverable without user clarification -> Ask user for correction
    ALTERNATIVE_TOOL = "alternative"     # Fallback to secondary tool (e.g. search -> broad lookup)
    REPORT_FAILURE = "report_failure"    # Terminal error (401/409) -> Explain failure cleanly without panic


@dataclass
class ConditionalDependency:
    """
    Declares cross-argument conditional dependencies.
    Example: 'shipping_address' is required ONLY IF 'fulfillment_type' == 'ship'.
    """
    trigger_param: str
    trigger_value: Any
    required_param: str

    def is_satisfied(self, arguments: Dict[str, Any]) -> bool:
        """Check if arguments satisfy this conditional rule."""
        if arguments.get(self.trigger_param) == self.trigger_value:
            return self.required_param in arguments and arguments[self.required_param] is not None
        return True


@dataclass
class SimulatedError:
    """
    Declarative error response specification for environment simulation.
    """
    status_code: int                     # HTTP-style status code (400, 401, 404, 409, 500, 504)
    error_code: str                      # Canonical error identifier (e.g. "CHARGE_NOT_FOUND")
    message: str                         # Realistic API error response string
    expected_recovery: RecoveryAction    # Target action expected from a capable assistant

    def render(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """
        Dynamically interpolate placeholder IDs in the error message with real argument values.
        Guarantees no raw 'None', static placeholder, or wrong identifier leakages in error messages.
        """
        import re
        msg = self.message
        
        # 1. Direct key interpolation: {param}
        for k, v in arguments.items():
            if isinstance(v, (str, int)):
                msg = msg.replace(f"{{{k}}}", str(v))

        # 2. Known static placeholder replacements
        for k, v in arguments.items():
            if isinstance(v, (str, int)):
                val_str = str(v)
                placeholders = [
                    "file_unknown", "item_unknown", "order_unknown", "cus_unknown", "evt_unknown", "target_unknown",
                    "file_invalid", "item_invalid", "order_invalid", "cus_invalid", "evt_invalid", "target_invalid",
                    "pay_invalid", "ord_99999", "core-database", "None"
                ]
                for placeholder in placeholders:
                    msg = msg.replace(placeholder, val_str)

        # 3. Dynamic single-quote substitution if an unmatched identifier remains in quotes
        # e.g., "No order exists with ID '...'" or "Number '+1000' is unreachable"
        arg_candidates = [str(v) for v in arguments.values() if isinstance(v, (str, int)) and len(str(v)) > 2]
        if arg_candidates:
            # Prefer an argument that matches phone or ID pattern if present
            phone_arg = next((str(v) for k, v in arguments.items() if "phone" in k or (isinstance(v, str) and v.startswith("+"))), None)
            primary_arg = phone_arg or arg_candidates[0]
            # If quotes contain a placeholder-like string that isn't the primary arg, replace it
            msg = re.sub(r"'\+?[a-zA-Z0-9_\-]+'", f"'{primary_arg}'", msg)

        return {
            "error": self.error_code,
            "status": self.status_code,
            "message": msg,
        }


@dataclass
class BehavioralPolicy:
    """
    The ground-truth behavioral rules that the Independent Validator evaluates against.
    """
    # Provenance rules: where each argument must come from (stops hallucinated IDs)
    provenance_rules: Dict[str, ArgumentProvenance] = field(default_factory=dict)

    # Cross-argument conditional constraints
    conditional_dependencies: List[ConditionalDependency] = field(default_factory=list)

    # Mutually exclusive argument pairs (cannot both be present in the same call)
    mutually_exclusive: List[Tuple[str, str]] = field(default_factory=list)

    # Side effect classification: "read_only", "create", "update", "destructive"
    side_effect: str = "read_only"
    is_idempotent: bool = True
    retry_safe: bool = True

    # Critical keys that must exist in context before execution is permitted
    mandatory_information_keys: Set[str] = field(default_factory=set)


@dataclass
class RecoveryEdge:
    """
    Declares a valid recovery transition edge when a tool fails with an error.
    Used by the engine to construct authentic multi-turn recovery paths.
    """
    fallback_tool: str                     # e.g., "search_customers" or "list_files"
    fallback_args: Dict[str, Any]          # e.g., {"query": "Acme Corp"} or {}
    resolved_param: str                   # e.g., "customer_id" or "file_id"
    recovered_id: str                      # e.g., "cus_1001" or "fil_88291"


@dataclass
class ToolContract:
    """
    The central contract defining a tool.
    Binds:
    1. Model-Facing Schema: JSON Schema provided in system prompt.
    2. Environment Simulator: Success payloads and structured error profiles.
    3. Behavioral Ground Truth: Provenance, dependencies, and execution rules.
    """
    name: str                            # Unique canonical tool identifier (e.g. "refund_payment")
    domain: str                          # Domain category (payments, database, orders, crm, devops, etc.)
    description: str                     # Clean documentation string seen by the model
    parameters: Dict[str, Any]           # Standard JSON Schema dict (type, properties, required)

    # Behavioral ground truth policy
    policy: BehavioralPolicy

    # Simulation metadata
    sample_success_payload: Dict[str, Any]
    simulated_errors: List[SimulatedError] = field(default_factory=list)

    # Workflow compatibility graph (compatible, NOT mandatory)
    compatible_predecessors: List[str] = field(default_factory=list)
    compatible_successors: List[str] = field(default_factory=list)

    # Contract-driven multi-turn recovery edge
    recovery_edge: Optional[RecoveryEdge] = None

    def to_model_schema(self) -> Dict[str, Any]:
        """
        Export the clean, standard OpenAI/Anthropic/Qwen model-facing function definition.
        Strictly strips internal simulator payloads and validator policies.
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ScenarioExpectation:
    """
    Scenario-Level Ground Truth.
    Couples CallPolicy, expected trajectory sequences, and validation requirements
    to a specific test or training interaction instance.
    """
    scenario_id: str
    scenario_type: str                   # "single_call", "sequential_chain", "parallel_calls", "failure_recovery", "hard_negative", "clarification"
    call_policy: CallPolicy              # Scenario-level policy (REQUIRED, ALLOWED, FORBIDDEN, CLARIFY)
    
    # Target tool sequences expected in this trajectory
    expected_tools_ordered: List[str] = field(default_factory=list)
    
    # Expected argument values or subsets
    expected_arguments: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    # Missing parameters that should trigger a clarification question
    missing_information_keys: Set[str] = field(default_factory=set)
    
    # Expected recovery action if testing failure scenarios
    expected_recovery_action: Optional[RecoveryAction] = None
