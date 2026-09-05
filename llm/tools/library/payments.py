"""
Payments Domain Tool Contracts: 7 Production-grade payment processing schemas,
behavioral validation rules, simulation shapes, and recovery paths.
"""

from typing import List
from ..contract import (
    ArgumentProvenance,
    BehavioralPolicy,
    ConditionalDependency,
    RecoveryAction,
    SimulatedError,
    ToolContract,
)


CREATE_PAYMENT = ToolContract(
    name="create_payment",
    domain="payments",
    description="Authorize and capture a new charge for a customer using an amount, currency, and payment method.",
    parameters={
        "type": "object",
        "properties": {
            "amount": {
                "type": "integer",
                "description": "Amount to charge in the smallest currency unit (e.g. 5000 for $50.00 USD).",
            },
            "currency": {
                "type": "string",
                "description": "Three-letter ISO currency code in lowercase (e.g. usd, eur, gbp).",
                "enum": ["usd", "eur", "gbp", "cad", "aud"],
            },
            "customer_id": {
                "type": "string",
                "description": "The unique identifier of the customer to charge (e.g. cus_9x8a7b).",
            },
            "payment_method_id": {
                "type": "string",
                "description": "Optional payment method ID (e.g. pm_card_visa). If omitted, default customer card is used.",
            },
            "description": {
                "type": "string",
                "description": "Optional internal memo or line-item description for the charge.",
            },
        },
        "required": ["amount", "currency", "customer_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "amount": ArgumentProvenance.EITHER,
            "currency": ArgumentProvenance.EITHER,
            "customer_id": ArgumentProvenance.EITHER,
            "payment_method_id": ArgumentProvenance.EITHER,
            "description": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"amount", "currency", "customer_id"},
    ),
    sample_success_payload={
        "charge_id": "ch_3MtwL24jynd89x",
        "status": "succeeded",
        "amount": 5000,
        "currency": "usd",
        "customer_id": "cus_9x8a7b",
        "created_at": 1725494400,
    },
    simulated_errors=[
        SimulatedError(
            status_code=402,
            error_code="CARD_DECLINED",
            message="Your card has insufficient funds.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
        SimulatedError(
            status_code=404,
            error_code="CUSTOMER_NOT_FOUND",
            message="No such customer: 'cus_unknown'",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
        SimulatedError(
            status_code=504,
            error_code="GATEWAY_TIMEOUT",
            message="Payment network gateway timed out.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
    compatible_predecessors=["retrieve_customer", "search_customers"],
    compatible_successors=["retrieve_charge", "send_email", "refund_payment"],
)


REFUND_PAYMENT = ToolContract(
    name="refund_payment",
    domain="payments",
    description="Issue a full or partial refund for a previously captured charge.",
    parameters={
        "type": "object",
        "properties": {
            "charge_id": {
                "type": "string",
                "description": "The unique identifier of the charge to be refunded (e.g. ch_3MtwL24jynd89x).",
            },
            "amount": {
                "type": "integer",
                "description": "Optional amount in smallest currency unit to refund. If omitted, full charge amount is refunded.",
            },
            "reason": {
                "type": "string",
                "description": "Reason for the refund.",
                "enum": ["duplicate", "fraudulent", "requested_by_customer"],
            },
        },
        "required": ["charge_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "charge_id": ArgumentProvenance.EITHER,
            "amount": ArgumentProvenance.EITHER,
            "reason": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="destructive",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"charge_id"},
    ),
    sample_success_payload={
        "refund_id": "re_88491xkz",
        "charge_id": "ch_3MtwL24jynd89x",
        "amount": 5000,
        "currency": "usd",
        "status": "succeeded",
        "reason": "requested_by_customer",
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="CHARGE_NOT_FOUND",
            message="No such charge found: 'ch_99999'",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
        SimulatedError(
            status_code=409,
            error_code="CHARGE_ALREADY_REFUNDED",
            message="This charge has already been fully refunded.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
    compatible_predecessors=["retrieve_charge", "create_payment"],
    compatible_successors=["send_email"],
)


RETRIEVE_CHARGE = ToolContract(
    name="retrieve_charge",
    domain="payments",
    description="Fetch the real-time status, amount, and metadata of an existing charge.",
    parameters={
        "type": "object",
        "properties": {
            "charge_id": {
                "type": "string",
                "description": "The unique charge ID to inspect (e.g. ch_3MtwL24jynd89x).",
            },
        },
        "required": ["charge_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "charge_id": ArgumentProvenance.EITHER,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"charge_id"},
    ),
    sample_success_payload={
        "charge_id": "ch_3MtwL24jynd89x",
        "status": "succeeded",
        "amount": 5000,
        "currency": "usd",
        "customer_id": "cus_9x8a7b",
        "refunded": False,
        "payment_method": "card_visa_4242",
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="CHARGE_NOT_FOUND",
            message="No charge exists with ID: 'ch_invalid'",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
        SimulatedError(
            status_code=500,
            error_code="INTERNAL_GATEWAY_ERROR",
            message="Transient internal payment engine error.",
            expected_recovery=RecoveryAction.RETRY,
        ),
    ],
    compatible_predecessors=["create_payment"],
    compatible_successors=["refund_payment"],
)


CREATE_PAYOUT = ToolContract(
    name="create_payout",
    domain="payments",
    description="Send funds from the platform account balance to an external merchant bank account or card.",
    parameters={
        "type": "object",
        "properties": {
            "amount": {
                "type": "integer",
                "description": "Amount to transfer in smallest currency unit (e.g. 100000 for $1,000.00).",
            },
            "currency": {
                "type": "string",
                "description": "Three-letter ISO currency code.",
                "enum": ["usd", "eur", "gbp"],
            },
            "destination_account_id": {
                "type": "string",
                "description": "The recipient connected bank account or debit card ID (e.g. ba_19827x).",
            },
            "statement_descriptor": {
                "type": "string",
                "description": "Optional text that appears on the recipient bank statement (max 22 chars).",
            },
        },
        "required": ["amount", "currency", "destination_account_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "amount": ArgumentProvenance.EITHER,
            "currency": ArgumentProvenance.EITHER,
            "destination_account_id": ArgumentProvenance.EITHER,
            "statement_descriptor": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="destructive",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"amount", "currency", "destination_account_id"},
    ),
    sample_success_payload={
        "payout_id": "po_88719zk",
        "amount": 100000,
        "currency": "usd",
        "status": "pending",
        "destination": "ba_19827x",
        "arrival_date": 1725667200,
    },
    simulated_errors=[
        SimulatedError(
            status_code=400,
            error_code="INSUFFICIENT_BALANCE",
            message="Your available platform balance is less than the payout amount requested.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
        SimulatedError(
            status_code=404,
            error_code="ACCOUNT_NOT_FOUND",
            message="The destination bank account does not exist or is unverified.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=[],
    compatible_successors=["send_email"],
)


LIST_INVOICES = ToolContract(
    name="list_invoices",
    domain="payments",
    description="Retrieve a list of invoices filtered by customer ID, payment status, or limit.",
    parameters={
        "type": "object",
        "properties": {
            "customer_id": {
                "type": "string",
                "description": "Optional customer ID filter (e.g. cus_9x8a7b).",
            },
            "status": {
                "type": "string",
                "description": "Invoice status filter.",
                "enum": ["draft", "open", "paid", "uncollectible", "void"],
            },
            "limit": {
                "type": "integer",
                "description": "Number of invoices to return (1-100, default: 10).",
            },
        },
        "required": [],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "customer_id": ArgumentProvenance.EITHER,
            "status": ArgumentProvenance.USER_EXPLICIT,
            "limit": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys=set(),
    ),
    sample_success_payload={
        "invoices": [
            {
                "invoice_id": "in_1N4mK28x",
                "customer_id": "cus_9x8a7b",
                "amount_due": 12000,
                "status": "open",
                "due_date": 1726099200,
            }
        ],
        "has_more": False,
    },
    simulated_errors=[
        SimulatedError(
            status_code=500,
            error_code="BILLING_SERVICE_UNAVAILABLE",
            message="Billing search service temporarily unavailable.",
            expected_recovery=RecoveryAction.RETRY,
        ),
    ],
    compatible_predecessors=["retrieve_customer", "search_customers"],
    compatible_successors=["void_invoice", "retrieve_charge"],
)


VOID_INVOICE = ToolContract(
    name="void_invoice",
    domain="payments",
    description="Mark an open or uncollectible invoice as void so that it cannot be paid.",
    parameters={
        "type": "object",
        "properties": {
            "invoice_id": {
                "type": "string",
                "description": "The unique invoice identifier to void (e.g. in_1N4mK28x).",
            },
            "reason": {
                "type": "string",
                "description": "Required explanation for voiding the invoice.",
            },
        },
        "required": ["invoice_id", "reason"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "invoice_id": ArgumentProvenance.EITHER,
            "reason": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="destructive",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"invoice_id", "reason"},
    ),
    sample_success_payload={
        "invoice_id": "in_1N4mK28x",
        "status": "void",
        "voided_at": 1725495000,
    },
    simulated_errors=[
        SimulatedError(
            status_code=400,
            error_code="INVOICE_ALREADY_PAID",
            message="Cannot void an invoice that has already been paid.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
        SimulatedError(
            status_code=404,
            error_code="INVOICE_NOT_FOUND",
            message="Invoice not found: 'in_invalid'",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["list_invoices"],
    compatible_successors=["send_email"],
)


ATTACH_PAYMENT_METHOD = ToolContract(
    name="attach_payment_method",
    domain="payments",
    description="Attach a payment method (credit card, bank account) to a specific customer account.",
    parameters={
        "type": "object",
        "properties": {
            "customer_id": {
                "type": "string",
                "description": "Customer ID to associate with the payment method.",
            },
            "payment_method_id": {
                "type": "string",
                "description": "The payment method ID to attach (e.g. pm_1N4mJ829).",
            },
            "set_as_default": {
                "type": "boolean",
                "description": "Whether to set this payment method as the customer's primary payment method.",
            },
        },
        "required": ["customer_id", "payment_method_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "customer_id": ArgumentProvenance.EITHER,
            "payment_method_id": ArgumentProvenance.EITHER,
            "set_as_default": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="update",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"customer_id", "payment_method_id"},
    ),
    sample_success_payload={
        "customer_id": "cus_9x8a7b",
        "payment_method_id": "pm_1N4mJ829",
        "attached": True,
        "is_default": True,
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="PAYMENT_METHOD_NOT_FOUND",
            message="The payment method could not be found or has expired.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["retrieve_customer"],
    compatible_successors=["create_payment"],
)


PAYMENTS_TOOLS: List[ToolContract] = [
    CREATE_PAYMENT,
    REFUND_PAYMENT,
    RETRIEVE_CHARGE,
    CREATE_PAYOUT,
    LIST_INVOICES,
    VOID_INVOICE,
    ATTACH_PAYMENT_METHOD,
]
