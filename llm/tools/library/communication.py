"""
Communication Domain Tool Contracts: 5 Production-grade messaging schemas,
email delivery, SMS notifications, and contact verification.
"""

from typing import List
from ..contract import (
    ArgumentProvenance,
    BehavioralPolicy,
    RecoveryAction,
    SimulatedError,
    ToolContract,
)


SEND_EMAIL = ToolContract(
    name="send_email",
    domain="communication",
    description="Send a formatted email message to a recipient.",
    parameters={
        "type": "object",
        "properties": {
            "recipient": {
                "type": "string",
                "description": "Destination email address (e.g. customer@example.com).",
            },
            "subject": {
                "type": "string",
                "description": "Subject header line of the email.",
            },
            "body": {
                "type": "string",
                "description": "Plain-text or HTML content of the message.",
            },
            "cc": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional carbon-copy email addresses.",
            },
        },
        "required": ["recipient", "subject", "body"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "recipient": ArgumentProvenance.EITHER,
            "subject": ArgumentProvenance.USER_EXPLICIT,
            "body": ArgumentProvenance.USER_EXPLICIT,
            "cc": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"recipient", "subject", "body"},
    ),
    sample_success_payload={
        "message_id": "msg_998129x",
        "recipient": "customer@example.com",
        "delivered": True,
        "timestamp": 1725496100,
    },
    simulated_errors=[
        SimulatedError(
            status_code=400,
            error_code="INVALID_EMAIL_ADDRESS",
            message="Recipient 'bad-email' is not a valid RFC email address.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["get_customer", "refund_payment", "lookup_order"],
    compatible_successors=[],
)


SEND_SMS = ToolContract(
    name="send_sms",
    domain="communication",
    description="Send an urgent text message or verification SMS to a mobile phone number.",
    parameters={
        "type": "object",
        "properties": {
            "phone_number": {
                "type": "string",
                "description": "E.164 formatted international phone number (e.g. +14155552671).",
            },
            "message": {
                "type": "string",
                "description": "SMS text body (max 160 characters per standard segment).",
            },
        },
        "required": ["phone_number", "message"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "phone_number": ArgumentProvenance.EITHER,
            "message": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"phone_number", "message"},
    ),
    sample_success_payload={
        "sms_id": "sms_77182a",
        "status": "sent",
        "phone_number": "+14155552671",
        "segments": 1,
    },
    simulated_errors=[
        SimulatedError(
            status_code=400,
            error_code="INVALID_PHONE_NUMBER",
            message="Number '+1000' is unreachable or unformatted.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["get_customer", "verify_phone_number"],
    compatible_successors=[],
)


CREATE_IN_APP_NOTIFICATION = ToolContract(
    name="create_in_app_notification",
    domain="communication",
    description="Publish an in-app banner or bell notification to a user's dashboard.",
    parameters={
        "type": "object",
        "properties": {
            "user_id": {
                "type": "string",
                "description": "Target user identifier.",
            },
            "title": {
                "type": "string",
                "description": "Short headline for notification.",
            },
            "message": {
                "type": "string",
                "description": "Notification content.",
            },
            "priority": {
                "type": "string",
                "enum": ["low", "normal", "high", "urgent"],
                "description": "Visual priority of the banner.",
            },
        },
        "required": ["user_id", "title", "message"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "user_id": ArgumentProvenance.EITHER,
            "title": ArgumentProvenance.USER_EXPLICIT,
            "message": ArgumentProvenance.USER_EXPLICIT,
            "priority": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"user_id", "title", "message"},
    ),
    sample_success_payload={
        "notification_id": "notif_449102",
        "user_id": "usr_102",
        "read": False,
        "created_at": 1725496200,
    },
    simulated_errors=[],
    compatible_predecessors=["get_customer"],
    compatible_successors=[],
)


LOOKUP_CONTACT = ToolContract(
    name="lookup_contact",
    domain="communication",
    description="Find communication handles (email, phone, Telegram) for a teammate or customer.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Name or handle to search (e.g. 'Sarah Connor', 'support-lead').",
            },
        },
        "required": ["query"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "query": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"query"},
    ),
    sample_success_payload={
        "contact": {
            "name": "Sarah Connor",
            "email": "sarah@example.com",
            "phone": "+14155558832",
            "role": "Security Engineer",
        },
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="CONTACT_NOT_FOUND",
            message="No contact directory match for 'unregistered_name'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=[],
    compatible_successors=["send_email", "send_sms"],
)


VERIFY_PHONE_NUMBER = ToolContract(
    name="verify_phone_number",
    domain="communication",
    description="Inspect a phone number for carrier type (mobile, landline, VoIP) and international validity.",
    parameters={
        "type": "object",
        "properties": {
            "phone_number": {
                "type": "string",
                "description": "Phone number string to validate.",
            },
        },
        "required": ["phone_number"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "phone_number": ArgumentProvenance.EITHER,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"phone_number"},
    ),
    sample_success_payload={
        "phone_number": "+14155552671",
        "valid": True,
        "carrier": "Verizon Wireless",
        "line_type": "mobile",
        "country_code": "US",
    },
    simulated_errors=[],
    compatible_predecessors=["get_customer"],
    compatible_successors=["send_sms"],
)


COMMUNICATION_TOOLS: List[ToolContract] = [
    SEND_EMAIL,
    SEND_SMS,
    CREATE_IN_APP_NOTIFICATION,
    LOOKUP_CONTACT,
    VERIFY_PHONE_NUMBER,
]
