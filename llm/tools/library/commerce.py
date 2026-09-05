"""
Commerce & Orders Domain Tool Contracts: 7 Production-grade e-commerce schemas,
inventory checks, order tracking, and shipment operations.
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


CREATE_ORDER = ToolContract(
    name="create_order",
    domain="commerce",
    description="Place a new customer order with line items and delivery address.",
    parameters={
        "type": "object",
        "properties": {
            "customer_id": {
                "type": "string",
                "description": "The unique customer ID placing the order (e.g. cus_9x8a7b).",
            },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string", "description": "Stock Keeping Unit product code."},
                        "quantity": {"type": "integer", "description": "Quantity to purchase (min: 1)."},
                        "unit_price": {"type": "integer", "description": "Unit price in cents."},
                    },
                    "required": ["sku", "quantity"],
                },
                "description": "List of line items included in the order.",
            },
            "shipping_address": {
                "type": "object",
                "properties": {
                    "street": {"type": "string"},
                    "city": {"type": "string"},
                    "postal_code": {"type": "string"},
                    "country": {"type": "string"},
                },
                "required": ["street", "city", "postal_code", "country"],
                "description": "Physical destination address for delivery.",
            },
        },
        "required": ["customer_id", "items", "shipping_address"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "customer_id": ArgumentProvenance.EITHER,
            "items": ArgumentProvenance.EITHER,
            "shipping_address": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"customer_id", "items", "shipping_address"},
    ),
    sample_success_payload={
        "order_id": "ord_88192a",
        "customer_id": "cus_9x8a7b",
        "total_cents": 12500,
        "status": "confirmed",
        "created_at": 1725495200,
    },
    simulated_errors=[
        SimulatedError(
            status_code=400,
            error_code="INSUFFICIENT_STOCK",
            message="Item SKU 'SKU-SHIRT-M' has only 0 units remaining.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
        SimulatedError(
            status_code=404,
            error_code="CUSTOMER_NOT_FOUND",
            message="Customer 'cus_unknown' does not exist.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["check_inventory", "get_customer"],
    compatible_successors=["create_payment", "lookup_order"],
)


LOOKUP_ORDER = ToolContract(
    name="lookup_order",
    domain="commerce",
    description="Retrieve details, line items, and current status of an order.",
    parameters={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "Unique order identifier (e.g. ord_88192a).",
            },
        },
        "required": ["order_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "order_id": ArgumentProvenance.EITHER,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"order_id"},
    ),
    sample_success_payload={
        "order_id": "ord_88192a",
        "customer_id": "cus_9x8a7b",
        "status": "processing",
        "items": [
            {"sku": "SKU-SHOES-42", "quantity": 1, "title": "Running Shoes"}
        ],
        "total_cents": 12500,
        "tracking_number": "trk_9918237",
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="ORDER_NOT_FOUND",
            message="No order exists with ID 'ord_99999'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["create_order"],
    compatible_successors=["track_shipment", "cancel_order", "refund_payment"],
)


CANCEL_ORDER = ToolContract(
    name="cancel_order",
    domain="commerce",
    description="Cancel an active order if it has not yet shipped.",
    parameters={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "Unique order ID to cancel.",
            },
            "reason": {
                "type": "string",
                "description": "Reason for cancellation.",
                "enum": ["customer_request", "item_out_of_stock", "fraudulent", "duplicate"],
            },
        },
        "required": ["order_id", "reason"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "order_id": ArgumentProvenance.EITHER,
            "reason": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="destructive",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"order_id", "reason"},
    ),
    sample_success_payload={
        "order_id": "ord_88192a",
        "status": "cancelled",
        "refund_initiated": True,
        "cancelled_at": 1725495500,
    },
    simulated_errors=[
        SimulatedError(
            status_code=409,
            error_code="ORDER_ALREADY_SHIPPED",
            message="Order ord_88192a has already shipped and cannot be cancelled. Request return instead.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
        SimulatedError(
            status_code=404,
            error_code="ORDER_NOT_FOUND",
            message="Order not found: 'ord_99999'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["lookup_order"],
    compatible_successors=["refund_payment", "send_email"],
)


TRACK_SHIPMENT = ToolContract(
    name="track_shipment",
    domain="commerce",
    description="Get real-time carrier tracking checkpoints and estimated delivery for a shipment.",
    parameters={
        "type": "object",
        "properties": {
            "tracking_number": {
                "type": "string",
                "description": "Carrier tracking number (e.g. trk_9918237).",
            },
            "carrier": {
                "type": "string",
                "description": "Shipping carrier name.",
                "enum": ["ups", "fedex", "dhl", "usps"],
            },
        },
        "required": ["tracking_number"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "tracking_number": ArgumentProvenance.EITHER,
            "carrier": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"tracking_number"},
    ),
    sample_success_payload={
        "tracking_number": "trk_9918237",
        "status": "in_transit",
        "carrier": "ups",
        "estimated_delivery": "2026-09-08T18:00:00Z",
        "last_checkpoint": "Departed Sorting Facility in Chicago, IL",
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="TRACKING_NOT_FOUND",
            message="Tracking number trk_invalid not recognized by carrier.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["lookup_order"],
    compatible_successors=[],
)


CHECK_INVENTORY = ToolContract(
    name="check_inventory",
    domain="commerce",
    description="Check real-time stock levels and availability for one or more product SKUs.",
    parameters={
        "type": "object",
        "properties": {
            "skus": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of product SKU codes to query.",
            },
            "warehouse_id": {
                "type": "string",
                "description": "Optional specific warehouse location ID to inspect.",
            },
        },
        "required": ["skus"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "skus": ArgumentProvenance.EITHER,
            "warehouse_id": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"skus"},
    ),
    sample_success_payload={
        "inventory": [
            {"sku": "SKU-SHOES-42", "in_stock": 142, "available": 130, "reserved": 12},
            {"sku": "SKU-SHIRT-M", "in_stock": 0, "available": 0, "reserved": 0},
        ],
    },
    simulated_errors=[],
    compatible_predecessors=[],
    compatible_successors=["create_order"],
)


APPLY_DISCOUNT_CODE = ToolContract(
    name="apply_discount_code",
    domain="commerce",
    description="Validate and apply a coupon or promotional discount code to an active draft order.",
    parameters={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "The order ID to apply discount to.",
            },
            "coupon_code": {
                "type": "string",
                "description": "Promotional coupon code (e.g. 'SUMMER20', 'WELCOME10').",
            },
        },
        "required": ["order_id", "coupon_code"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "order_id": ArgumentProvenance.EITHER,
            "coupon_code": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="update",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"order_id", "coupon_code"},
    ),
    sample_success_payload={
        "order_id": "ord_88192a",
        "coupon_code": "SUMMER20",
        "discount_applied_cents": 2500,
        "new_total_cents": 10000,
        "status": "success",
    },
    simulated_errors=[
        SimulatedError(
            status_code=400,
            error_code="COUPON_EXPIRED",
            message="Discount code 'SUMMER20' expired on 2026-08-31.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
    compatible_predecessors=["create_order", "lookup_order"],
    compatible_successors=["create_payment"],
)


UPDATE_SHIPPING_ADDRESS = ToolContract(
    name="update_shipping_address",
    domain="commerce",
    description="Update the delivery address for an unfulfilled order.",
    parameters={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "Unique order identifier.",
            },
            "new_address": {
                "type": "object",
                "properties": {
                    "street": {"type": "string"},
                    "city": {"type": "string"},
                    "postal_code": {"type": "string"},
                    "country": {"type": "string"},
                },
                "required": ["street", "city", "postal_code", "country"],
                "description": "Updated destination address.",
            },
        },
        "required": ["order_id", "new_address"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "order_id": ArgumentProvenance.EITHER,
            "new_address": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="update",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"order_id", "new_address"},
    ),
    sample_success_payload={
        "order_id": "ord_88192a",
        "address_updated": True,
        "new_destination": "456 Market St, San Francisco, CA 94105",
    },
    simulated_errors=[
        SimulatedError(
            status_code=409,
            error_code="ORDER_LOCKED_FOR_DISPATCH",
            message="Order is currently on packing line and address cannot be modified.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
    compatible_predecessors=["lookup_order"],
    compatible_successors=["lookup_order"],
)


COMMERCE_TOOLS: List[ToolContract] = [
    CREATE_ORDER,
    LOOKUP_ORDER,
    CANCEL_ORDER,
    TRACK_SHIPMENT,
    CHECK_INVENTORY,
    APPLY_DISCOUNT_CODE,
    UPDATE_SHIPPING_ADDRESS,
]
