"""
CRM & Customer Domain Tool Contracts: 5 Production-grade customer relationship schemas,
search capabilities, activity history, and profile updates.
"""

from typing import List
from ..contract import (
    ArgumentProvenance,
    BehavioralPolicy,
    RecoveryAction,
    RecoveryEdge,
    SimulatedError,
    ToolContract,
)


CREATE_CUSTOMER = ToolContract(
    name="create_customer",
    domain="crm",
    description="Create a new customer profile record in the CRM.",
    parameters={
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "Primary contact email address for the customer.",
            },
            "name": {
                "type": "string",
                "description": "Full name of the customer.",
            },
            "phone": {
                "type": "string",
                "description": "Optional international format phone number (e.g. +14155552671).",
            },
            "company": {
                "type": "string",
                "description": "Optional organization or company name.",
            },
        },
        "required": ["email", "name"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "email": ArgumentProvenance.USER_EXPLICIT,
            "name": ArgumentProvenance.USER_EXPLICIT,
            "phone": ArgumentProvenance.USER_EXPLICIT,
            "company": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"email", "name"},
    ),
    sample_success_payload={
        "customer_id": "cus_9x8a7b",
        "email": "alex.smith@example.com",
        "name": "Alex Smith",
        "created_at": 1725495800,
    },
    simulated_errors=[
        SimulatedError(
            status_code=409,
            error_code="CUSTOMER_EMAIL_EXISTS",
            message="A customer with email 'alex.smith@example.com' already exists (ID: cus_9x8a7b).",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
    compatible_predecessors=[],
    compatible_successors=["create_payment", "create_order", "send_email"],
)


GET_CUSTOMER = ToolContract(
    name="get_customer",
    domain="crm",
    description="Fetch the complete customer profile including email, phone, and lifetime stats by customer ID.",
    parameters={
        "type": "object",
        "properties": {
            "customer_id": {
                "type": "string",
                "description": "The unique customer ID (e.g. cus_9x8a7b).",
            },
        },
        "required": ["customer_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "customer_id": ArgumentProvenance.EITHER,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"customer_id"},
    ),
    sample_success_payload={
        "customer_id": "cus_9x8a7b",
        "name": "Alex Smith",
        "email": "alex.smith@example.com",
        "phone": "+14155552671",
        "total_spent_cents": 34500,
        "total_orders": 4,
        "tier": "gold",
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="CUSTOMER_NOT_FOUND",
            message="No customer found with ID 'cus_unknown'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["search_customers"],
    compatible_successors=["update_customer", "create_order", "create_payment", "list_customer_activity"],
    recovery_edge=RecoveryEdge(
        fallback_tool="search_customers",
        fallback_args={"query": "Acme Corp"},
        resolved_param="customer_id",
        recovered_id="cus_1001",
    ),
)


SEARCH_CUSTOMERS = ToolContract(
    name="search_customers",
    domain="crm",
    description="Search for customers by name, email, or company substring.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search keyword query (e.g. 'Alex', 'acme.com', '555-2671').",
            },
            "limit": {
                "type": "integer",
                "description": "Max matching records to return (1-50, default: 5).",
            },
        },
        "required": ["query"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "query": ArgumentProvenance.USER_EXPLICIT,
            "limit": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"query"},
    ),
    sample_success_payload={
        "matches": [
            {
                "customer_id": "cus_9x8a7b",
                "name": "Alex Smith",
                "email": "alex.smith@example.com",
                "company": "Acme Corp",
            }
        ],
        "total_results": 1,
    },
    simulated_errors=[],
    compatible_predecessors=[],
    compatible_successors=["get_customer", "create_payment", "create_order"],
)


UPDATE_CUSTOMER = ToolContract(
    name="update_customer",
    domain="crm",
    description="Update contact information, name, or metadata on an existing customer record.",
    parameters={
        "type": "object",
        "properties": {
            "customer_id": {
                "type": "string",
                "description": "Customer ID to modify.",
            },
            "name": {
                "type": "string",
                "description": "Optional updated full name.",
            },
            "email": {
                "type": "string",
                "description": "Optional updated email address.",
            },
            "phone": {
                "type": "string",
                "description": "Optional updated phone number.",
            },
        },
        "required": ["customer_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "customer_id": ArgumentProvenance.EITHER,
            "name": ArgumentProvenance.USER_EXPLICIT,
            "email": ArgumentProvenance.USER_EXPLICIT,
            "phone": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="update",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"customer_id"},
    ),
    sample_success_payload={
        "customer_id": "cus_9x8a7b",
        "updated": True,
        "fields_changed": ["email"],
        "status": "success",
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="CUSTOMER_NOT_FOUND",
            message="Cannot update nonexistent customer 'cus_invalid'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["get_customer", "search_customers"],
    compatible_successors=["get_customer"],
    recovery_edge=RecoveryEdge(
        fallback_tool="search_customers",
        fallback_args={"query": "Acme Corp"},
        resolved_param="customer_id",
        recovered_id="cus_1001",
    ),
)


LIST_CUSTOMER_ACTIVITY = ToolContract(
    name="list_customer_activity",
    domain="crm",
    description="Retrieve a chronological audit log of recent customer interactions, orders, and support tickets.",
    parameters={
        "type": "object",
        "properties": {
            "customer_id": {
                "type": "string",
                "description": "The customer ID to inspect.",
            },
            "event_type": {
                "type": "string",
                "description": "Optional event filter.",
                "enum": ["order_placed", "payment_succeeded", "ticket_opened", "login"],
            },
            "limit": {
                "type": "integer",
                "description": "Number of activities to fetch (default: 10).",
            },
        },
        "required": ["customer_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "customer_id": ArgumentProvenance.EITHER,
            "event_type": ArgumentProvenance.USER_EXPLICIT,
            "limit": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"customer_id"},
    ),
    sample_success_payload={
        "customer_id": "cus_9x8a7b",
        "activities": [
            {"event": "order_placed", "order_id": "ord_88192a", "timestamp": 1725495200},
            {"event": "payment_succeeded", "charge_id": "ch_3MtwL24jynd89x", "timestamp": 1725494400},
        ],
    },
    simulated_errors=[],
    compatible_predecessors=["get_customer", "search_customers"],
    compatible_successors=["lookup_order", "retrieve_charge"],
)


CRM_TOOLS: List[ToolContract] = [
    CREATE_CUSTOMER,
    GET_CUSTOMER,
    SEARCH_CUSTOMERS,
    UPDATE_CUSTOMER,
    LIST_CUSTOMER_ACTIVITY,
]
