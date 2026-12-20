"""
Nigeria Business Operations Domain Tool Contracts: 6 simulated commercial workflow tools
for Naira fintech, WhatsApp commerce, payment reconciliation, KYC, and specialist intake routing.
"""

from typing import List
from ..contract import (
    ArgumentProvenance,
    BehavioralPolicy,
    RecoveryAction,
    SimulatedError,
    ToolContract,
)


VERIFY_NIP_TRANSFER = ToolContract(
    name="verify_nip_transfer",
    domain="nigeria_ops",
    description="Verify a simulated NIBSS Instant Payment (NIP) bank transfer using its session ID and expected amount in kobo.",
    parameters={
        "type": "object",
        "properties": {
            "session_id": {
                "type": "string",
                "description": "Unique NIP transfer session reference ID (e.g. nip_20260905_001).",
            },
            "expected_amount_kobo": {
                "type": "integer",
                "description": "Optional expected transfer amount in kobo (e.g. 500000 for 5,000 NGN).",
            },
        },
        "required": ["session_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "session_id": ArgumentProvenance.EITHER,
            "expected_amount_kobo": ArgumentProvenance.EITHER,
        },
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"session_id"},
    ),
    sample_success_payload={
        "session_id": "nip_20260905_001",
        "status": "settled",
        "amount_kobo": 45000000,
        "currency": "NGN",
        "sender_bank": "GTBank",
        "settled_at": "2026-09-05T11:30:00Z",
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="NIP_SESSION_NOT_FOUND",
            message="No NIP transfer record found for the supplied session_id.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
)

GET_NAIRA_WALLET_BALANCE = ToolContract(
    name="get_naira_wallet_balance",
    domain="nigeria_ops",
    description="Retrieve a customer's simulated Naira wallet balance (in kobo) and recent transaction summary.",
    parameters={
        "type": "object",
        "properties": {
            "customer_id": {
                "type": "string",
                "description": "Unique customer identifier (e.g. cus_1002).",
            },
            "include_recent_txns": {
                "type": "boolean",
                "description": "Whether to include the last 5 wallet ledger entries.",
            },
        },
        "required": ["customer_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "customer_id": ArgumentProvenance.EITHER,
            "include_recent_txns": ArgumentProvenance.EITHER,
        },
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"customer_id"},
    ),
    sample_success_payload={
        "customer_id": "cus_1002",
        "currency": "NGN",
        "available_balance_kobo": 1850000,
        "ledger_balance_kobo": 1850000,
        "recent_transactions": [],
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="WALLET_NOT_FOUND",
            message="No Naira wallet found for the specified customer_id.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
)

RECONCILE_PAYMENT_RECEIPT = ToolContract(
    name="reconcile_payment_receipt",
    domain="nigeria_ops",
    description="Reconcile a customer payment transfer reference and paid amount against an open invoice or order.",
    parameters={
        "type": "object",
        "properties": {
            "invoice_id": {
                "type": "string",
                "description": "Invoice ID to reconcile against (e.g. inv_7001).",
            },
            "transfer_reference": {
                "type": "string",
                "description": "Bank transfer or NIP session reference provided by the customer.",
            },
            "paid_amount_kobo": {
                "type": "integer",
                "description": "Amount paid in kobo as shown on the transfer receipt.",
            },
        },
        "required": ["invoice_id", "transfer_reference", "paid_amount_kobo"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "invoice_id": ArgumentProvenance.EITHER,
            "transfer_reference": ArgumentProvenance.EITHER,
            "paid_amount_kobo": ArgumentProvenance.EITHER,
        },
        side_effect="update",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"invoice_id", "transfer_reference", "paid_amount_kobo"},
    ),
    sample_success_payload={
        "invoice_id": "inv_7001",
        "transfer_reference": "nip_20260905_001",
        "reconciled": True,
        "invoice_status": "paid",
        "variance_kobo": 0,
    },
    simulated_errors=[
        SimulatedError(
            status_code=409,
            error_code="AMOUNT_MISMATCH",
            message="Paid amount does not match the invoice amount due.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
)

SEND_WHATSAPP_MESSAGE = ToolContract(
    name="send_whatsapp_message",
    domain="nigeria_ops",
    description="Send a simulated WhatsApp Business message or payment/order update to a customer phone number.",
    parameters={
        "type": "object",
        "properties": {
            "phone_number": {
                "type": "string",
                "description": "Customer phone number in international format (e.g. +2348035550142).",
            },
            "message": {
                "type": "string",
                "description": "Message body to deliver on WhatsApp.",
            },
            "template_name": {
                "type": "string",
                "description": "Optional pre-approved WhatsApp template name for outside-window notifications.",
            },
        },
        "required": ["phone_number", "message"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "phone_number": ArgumentProvenance.EITHER,
            "message": ArgumentProvenance.EITHER,
            "template_name": ArgumentProvenance.SYSTEM_CONTEXT,
        },
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"phone_number", "message"},
    ),
    sample_success_payload={
        "wa_message_id": "wamid_901234",
        "phone_number": "+2348035550142",
        "status": "sent",
        "channel": "whatsapp",
    },
    simulated_errors=[
        SimulatedError(
            status_code=400,
            error_code="INVALID_WHATSAPP_NUMBER",
            message="Recipient phone number is not valid for WhatsApp delivery.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
)

CHECK_KYC_STATUS = ToolContract(
    name="check_kyc_status",
    domain="nigeria_ops",
    description="Check a customer's simulated KYC verification tier (Tier 1, Tier 2, Tier 3) and daily transaction limits.",
    parameters={
        "type": "object",
        "properties": {
            "customer_id": {
                "type": "string",
                "description": "Unique customer ID (e.g. cus_1003).",
            },
        },
        "required": ["customer_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={"customer_id": ArgumentProvenance.EITHER},
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"customer_id"},
    ),
    sample_success_payload={
        "customer_id": "cus_1003",
        "kyc_tier": "tier_2",
        "verified": True,
        "daily_limit_ngn": 500000,
        "missing_documents": ["utility_bill"],
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="CUSTOMER_NOT_FOUND",
            message="Customer KYC profile not found.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
)

ROUTE_SPECIALIST_INTAKE = ToolContract(
    name="route_specialist_intake",
    domain="nigeria_ops",
    description="Classify a private user intake request and route it automatically to the appropriate specialist queue.",
    parameters={
        "type": "object",
        "properties": {
            "intake_id": {
                "type": "string",
                "description": "Unique intake ticket ID (e.g. int_4401).",
            },
            "category": {
                "type": "string",
                "description": "Matched specialist category.",
                "enum": [
                    "trauma_and_crisis",
                    "legal_and_forensic_stress",
                    "relationship_and_family",
                    "anxiety_and_burnout",
                    "general_support",
                ],
            },
            "urgency": {
                "type": "string",
                "description": "Priority level for specialist assignment.",
                "enum": ["low", "normal", "high", "urgent"],
            },
            "summary_note": {
                "type": "string",
                "description": "Short neutral routing note for the assigned specialist.",
            },
        },
        "required": ["intake_id", "category", "urgency"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "intake_id": ArgumentProvenance.EITHER,
            "category": ArgumentProvenance.EITHER,
            "urgency": ArgumentProvenance.EITHER,
            "summary_note": ArgumentProvenance.EITHER,
        },
        side_effect="create",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"intake_id", "category", "urgency"},
    ),
    sample_success_payload={
        "intake_id": "int_4401",
        "assigned_queue": "legal_and_forensic_stress",
        "assigned_specialist": "Dr. Sade Olawale",
        "urgency": "high",
        "status": "routed",
    },
    simulated_errors=[
        SimulatedError(
            status_code=400,
            error_code="INVALID_CATEGORY",
            message="Unknown specialist routing category.",
            expected_recovery=RecoveryAction.RETRY,
        ),
    ],
)


NIGERIA_OPS_TOOLS: List[ToolContract] = [
    VERIFY_NIP_TRANSFER,
    GET_NAIRA_WALLET_BALANCE,
    RECONCILE_PAYMENT_RECEIPT,
    SEND_WHATSAPP_MESSAGE,
    CHECK_KYC_STATUS,
    ROUTE_SPECIALIST_INTAKE,
]
