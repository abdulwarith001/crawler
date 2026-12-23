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


ANALYZE_BUSINESS_REVENUE = ToolContract(
    name="analyze_business_revenue",
    domain="nigeria_ops",
    description="Analyze a Nigerian business's Naira revenue, peak sales day, average daily revenue, or expense breakdown over a specified period (amounts in kobo; 100 kobo = 1 NGN).",
    parameters={
        "type": "object",
        "properties": {
            "merchant_id": {"type": "string", "description": "Business/merchant account ID (e.g. mer_001)."},
            "period": {
                "type": "string",
                "description": "Reporting window for statement analysis.",
                "enum": ["last_30_days", "last_quarter", "last_6_months", "ytd"],
            },
            "metric": {
                "type": "string",
                "description": "Financial metric to compute from the statement.",
                "enum": ["total_revenue", "peak_day", "average_daily_revenue", "expense_breakdown"],
            },
        },
        "required": ["merchant_id", "period", "metric"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "merchant_id": ArgumentProvenance.EITHER,
            "period": ArgumentProvenance.EITHER,
            "metric": ArgumentProvenance.EITHER,
        },
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"merchant_id", "period", "metric"},
    ),
    sample_success_payload={
        "merchant_id": "mer_001",
        "period": "last_6_months",
        "metric": "total_revenue",
        "currency": "NGN",
        "total_revenue_kobo": 635700000,
        "paid_invoice_count": 15,
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="MERCHANT_NOT_FOUND",
            message="No business statement records found for merchant_id.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
)

CREATE_NAIRA_INVOICE = ToolContract(
    name="create_naira_invoice",
    domain="nigeria_ops",
    description="Create a Naira (NGN) invoice for a customer with optional 7.5% Nigerian VAT (subtotal_kobo in kobo; 100 kobo = 1 NGN).",
    parameters={
        "type": "object",
        "properties": {
            "customer_id": {"type": "string", "description": "Customer ID (e.g. cus_1001)."},
            "description": {"type": "string", "description": "Line item summary."},
            "subtotal_kobo": {"type": "integer", "description": "Invoice subtotal in kobo (e.g. 5000000 for 50,000 NGN)."},
            "apply_vat": {"type": "boolean", "description": "Whether to apply 7.5% Nigerian VAT."},
            "due_days": {"type": "integer", "description": "Number of days until due (e.g. 7 or 14)."},
        },
        "required": ["customer_id", "description", "subtotal_kobo"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "customer_id": ArgumentProvenance.EITHER,
            "description": ArgumentProvenance.EITHER,
            "subtotal_kobo": ArgumentProvenance.EITHER,
            "apply_vat": ArgumentProvenance.EITHER,
            "due_days": ArgumentProvenance.EITHER,
        },
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"customer_id", "description", "subtotal_kobo"},
    ),
    sample_success_payload={
        "invoice_id": "inv_ng_8001",
        "customer_id": "cus_1001",
        "currency": "NGN",
        "subtotal_kobo": 5000000,
        "vat_kobo": 375000,
        "total_due_kobo": 5375000,
        "status": "open",
    },
    simulated_errors=[
        SimulatedError(
            status_code=400,
            error_code="INVALID_AMOUNT",
            message="Invoice subtotal_kobo must be a positive integer.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
)

CATEGORIZE_BANK_TRANSACTIONS = ToolContract(
    name="categorize_bank_transactions",
    domain="nigeria_ops",
    description="Categorize recent Naira bank statement inflows and outflows for a business account (sales, rent, power, payroll, supplier) in kobo.",
    parameters={
        "type": "object",
        "properties": {
            "account_id": {"type": "string", "description": "Business bank account ID (e.g. acct_ng_01)."},
            "period": {"type": "string", "enum": ["last_7_days", "last_30_days", "last_quarter"]},
        },
        "required": ["account_id", "period"],
    },
    policy=BehavioralPolicy(
        provenance_rules={"account_id": ArgumentProvenance.EITHER, "period": ArgumentProvenance.EITHER},
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"account_id", "period"},
    ),
    sample_success_payload={
        "account_id": "acct_ng_01",
        "period": "last_30_days",
        "currency": "NGN",
        "categories_kobo": {"sales": 420000000, "payroll": -150000000, "power_diesel": -35000000, "suppliers": -110000000},
    },
    simulated_errors=[
        SimulatedError(status_code=404, error_code="ACCOUNT_NOT_FOUND", message="Bank account not found.", expected_recovery=RecoveryAction.REPORT_FAILURE),
    ],
)

CALCULATE_LOAN_REPAYMENT = ToolContract(
    name="calculate_loan_repayment",
    domain="nigeria_ops",
    description="Calculate an SME or personal Naira loan repayment schedule given principal_kobo, monthly_interest_rate_pct, and tenure_months.",
    parameters={
        "type": "object",
        "properties": {
            "principal_kobo": {"type": "integer", "description": "Loan principal in kobo (100 kobo = 1 NGN)."},
            "monthly_interest_rate_pct": {"type": "number", "description": "Monthly interest rate percentage (e.g. 3.5)."},
            "tenure_months": {"type": "integer", "description": "Repayment duration in months (e.g. 6 or 12)."},
        },
        "required": ["principal_kobo", "monthly_interest_rate_pct", "tenure_months"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "principal_kobo": ArgumentProvenance.EITHER,
            "monthly_interest_rate_pct": ArgumentProvenance.EITHER,
            "tenure_months": ArgumentProvenance.EITHER,
        },
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"principal_kobo", "monthly_interest_rate_pct", "tenure_months"},
    ),
    sample_success_payload={
        "currency": "NGN",
        "principal_kobo": 100000000,
        "monthly_installment_kobo": 19666667,
        "total_interest_kobo": 18000000,
        "total_repayment_kobo": 118000000,
        "tenure_months": 6,
    },
    simulated_errors=[
        SimulatedError(status_code=400, error_code="INVALID_TENURE", message="tenure_months must be between 1 and 60.", expected_recovery=RecoveryAction.ASK_USER),
    ],
)

LOG_PAYMENT_DISPUTE = ToolContract(
    name="log_payment_dispute",
    domain="nigeria_ops",
    description="Open a failed-debit, double-charge, or NIP reversal dispute ticket for a Nigerian payment transaction.",
    parameters={
        "type": "object",
        "properties": {
            "customer_id": {"type": "string", "description": "Customer ID."},
            "transaction_ref": {"type": "string", "description": "NIP session ID or payment reference."},
            "dispute_reason": {"type": "string", "enum": ["debited_not_credited", "duplicate_charge", "unauthorized_debit", "partial_settlement"]},
            "amount_kobo": {"type": "integer", "description": "Disputed amount in kobo (100 kobo = 1 NGN)."},
        },
        "required": ["customer_id", "transaction_ref", "dispute_reason", "amount_kobo"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "customer_id": ArgumentProvenance.EITHER,
            "transaction_ref": ArgumentProvenance.EITHER,
            "dispute_reason": ArgumentProvenance.EITHER,
            "amount_kobo": ArgumentProvenance.EITHER,
        },
        side_effect="create",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"customer_id", "transaction_ref", "dispute_reason", "amount_kobo"},
    ),
    sample_success_payload={
        "dispute_id": "dsp_5001",
        "transaction_ref": "nip_20260905_001",
        "status": "open",
        "sla_hours": 24,
        "currency": "NGN",
        "amount_kobo": 45000000,
    },
    simulated_errors=[
        SimulatedError(status_code=409, error_code="DISPUTE_ALREADY_OPEN", message="An active dispute already exists for this transaction_ref.", expected_recovery=RecoveryAction.REPORT_FAILURE),
    ],
)

CHECK_EXPENSE_POLICY = ToolContract(
    name="check_expense_policy",
    domain="nigeria_ops",
    description="Validate a corporate spend request in kobo against department budget caps and approval rules.",
    parameters={
        "type": "object",
        "properties": {
            "department": {"type": "string", "enum": ["engineering", "sales", "operations", "marketing", "finance"]},
            "category": {"type": "string", "enum": ["software", "travel", "logistics", "office_supplies", "marketing_ads"]},
            "amount_kobo": {"type": "integer", "description": "Requested spend in kobo (100 kobo = 1 NGN)."},
        },
        "required": ["department", "category", "amount_kobo"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "department": ArgumentProvenance.EITHER,
            "category": ArgumentProvenance.EITHER,
            "amount_kobo": ArgumentProvenance.EITHER,
        },
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"department", "category", "amount_kobo"},
    ),
    sample_success_payload={
        "department": "operations",
        "category": "logistics",
        "currency": "NGN",
        "amount_kobo": 15000000,
        "within_policy": True,
        "approval_required": "auto_approved",
    },
    simulated_errors=[
        SimulatedError(status_code=400, error_code="UNKNOWN_DEPARTMENT", message="Unrecognized corporate department.", expected_recovery=RecoveryAction.ASK_USER),
    ],
)

PURCHASE_ELECTRICITY_TOKEN = ToolContract(
    name="purchase_electricity_token",
    domain="nigeria_ops",
    description="Vend a simulated Nigerian prepaid electricity meter token (IKEDC, EKEDC, AEDC, IBEDC) for amount_kobo (100 kobo = 1 NGN).",
    parameters={
        "type": "object",
        "properties": {
            "disco": {"type": "string", "enum": ["IKEDC", "EKEDC", "AEDC", "IBEDC", "EEDC"]},
            "meter_number": {"type": "string", "description": "11- or 13-digit prepaid meter number."},
            "amount_kobo": {"type": "integer", "description": "Vend amount in kobo (e.g. 2000000 for 20,000 NGN)."},
        },
        "required": ["disco", "meter_number", "amount_kobo"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "disco": ArgumentProvenance.EITHER,
            "meter_number": ArgumentProvenance.EITHER,
            "amount_kobo": ArgumentProvenance.EITHER,
        },
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"disco", "meter_number", "amount_kobo"},
    ),
    sample_success_payload={
        "disco": "IKEDC",
        "meter_number": "45012345678",
        "currency": "NGN",
        "amount_kobo": 2000000,
        "units_kwh": 95.2,
        "token": "4812-9034-7712-6640-1129",
        "status": "vended",
    },
    simulated_errors=[
        SimulatedError(status_code=404, error_code="METER_NOT_FOUND", message="Prepaid meter number could not be verified with DisCo.", expected_recovery=RecoveryAction.ASK_USER),
    ],
)

VEND_AIRTIME_OR_DATA = ToolContract(
    name="vend_airtime_or_data",
    domain="nigeria_ops",
    description="Purchase simulated Nigerian mobile airtime or data bundle (MTN, Airtel, Glo, 9mobile) in kobo (100 kobo = 1 NGN).",
    parameters={
        "type": "object",
        "properties": {
            "network": {"type": "string", "enum": ["MTN", "Airtel", "Glo", "9mobile"]},
            "phone_e164": {"type": "string", "description": "Recipient phone number in E.164 format (e.g. +2348012345678)."},
            "product_type": {"type": "string", "enum": ["airtime", "data_bundle"]},
            "amount_kobo": {"type": "integer", "description": "Amount in kobo (e.g. 200000 for 2,000 NGN)."},
        },
        "required": ["network", "phone_e164", "product_type", "amount_kobo"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "network": ArgumentProvenance.EITHER,
            "phone_e164": ArgumentProvenance.EITHER,
            "product_type": ArgumentProvenance.EITHER,
            "amount_kobo": ArgumentProvenance.EITHER,
        },
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"network", "phone_e164", "product_type", "amount_kobo"},
    ),
    sample_success_payload={
        "reference": "vtu_99012",
        "network": "MTN",
        "phone_e164": "+2348012345678",
        "product_type": "data_bundle",
        "currency": "NGN",
        "amount_kobo": 200000,
        "status": "completed",
    },
    simulated_errors=[
        SimulatedError(status_code=400, error_code="INVALID_PHONE", message="Phone number must be a valid +234 Nigerian number.", expected_recovery=RecoveryAction.ASK_USER),
    ],
)


NIGERIA_OPS_TOOLS: List[ToolContract] = [
    VERIFY_NIP_TRANSFER,
    GET_NAIRA_WALLET_BALANCE,
    RECONCILE_PAYMENT_RECEIPT,
    SEND_WHATSAPP_MESSAGE,
    CHECK_KYC_STATUS,
    ROUTE_SPECIALIST_INTAKE,
    ANALYZE_BUSINESS_REVENUE,
    CREATE_NAIRA_INVOICE,
    CATEGORIZE_BANK_TRANSACTIONS,
    CALCULATE_LOAN_REPAYMENT,
    LOG_PAYMENT_DISPUTE,
    CHECK_EXPENSE_POLICY,
    PURCHASE_ELECTRICITY_TOKEN,
    VEND_AIRTIME_OR_DATA,
]
