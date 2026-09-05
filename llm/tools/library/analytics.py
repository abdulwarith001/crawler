"""
Analytics & Metrics Domain Tool Contracts: 3 Production-grade business intelligence schemas,
metric aggregation, telemetry events, and report generation.
"""

from typing import List
from ..contract import (
    ArgumentProvenance,
    BehavioralPolicy,
    RecoveryAction,
    SimulatedError,
    ToolContract,
)


QUERY_METRICS = ToolContract(
    name="query_metrics",
    domain="analytics",
    description="Aggregate numerical timeseries metrics (e.g. revenue, active users, error rates) over a date range.",
    parameters={
        "type": "object",
        "properties": {
            "metric_name": {
                "type": "string",
                "enum": ["gross_revenue", "daily_active_users", "api_error_rate", "churn_rate"],
                "description": "Metric identifier to aggregate.",
            },
            "start_date": {
                "type": "string",
                "description": "ISO start date (e.g. '2026-08-01').",
            },
            "end_date": {
                "type": "string",
                "description": "ISO end date (e.g. '2026-08-31').",
            },
            "interval": {
                "type": "string",
                "enum": ["hour", "day", "week", "month"],
                "description": "Time bucket grouping granularity (default: 'day').",
            },
        },
        "required": ["metric_name", "start_date", "end_date"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "metric_name": ArgumentProvenance.USER_EXPLICIT,
            "start_date": ArgumentProvenance.USER_EXPLICIT,
            "end_date": ArgumentProvenance.USER_EXPLICIT,
            "interval": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"metric_name", "start_date", "end_date"},
    ),
    sample_success_payload={
        "metric": "gross_revenue",
        "currency": "usd",
        "total_value": 482910.00,
        "interval": "day",
        "data_points": 31,
    },
    simulated_errors=[],
    compatible_predecessors=[],
    compatible_successors=["generate_summary_report"],
)


GENERATE_SUMMARY_REPORT = ToolContract(
    name="generate_summary_report",
    domain="analytics",
    description="Compile an executive summary report across revenue, customers, and operations.",
    parameters={
        "type": "object",
        "properties": {
            "report_type": {
                "type": "string",
                "enum": ["financial_summary", "user_growth", "operational_health"],
                "description": "Standardized report category.",
            },
            "period": {
                "type": "string",
                "enum": ["last_7_days", "last_30_days", "quarter_to_date"],
                "description": "Report evaluation period.",
            },
        },
        "required": ["report_type", "period"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "report_type": ArgumentProvenance.USER_EXPLICIT,
            "period": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"report_type", "period"},
    ),
    sample_success_payload={
        "report_id": "rep_991823x",
        "report_type": "financial_summary",
        "period": "last_30_days",
        "summary": {
            "total_revenue": "$482,910.00",
            "mrr_growth_pct": "+12.4%",
            "net_churn_pct": "1.1%",
        },
    },
    simulated_errors=[],
    compatible_predecessors=["query_metrics"],
    compatible_successors=["upload_file", "send_email"],
)


TRACK_CUSTOM_EVENT = ToolContract(
    name="track_custom_event",
    domain="analytics",
    description="Log a custom product telemetry event or business milestone.",
    parameters={
        "type": "object",
        "properties": {
            "event_name": {
                "type": "string",
                "description": "Identifier of the event (e.g. 'checkout_completed', 'feature_toggled').",
            },
            "properties": {
                "type": "object",
                "description": "Arbitrary key-value payload associated with the event.",
            },
        },
        "required": ["event_name"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "event_name": ArgumentProvenance.USER_EXPLICIT,
            "properties": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="create",
        is_idempotent=False,
        retry_safe=True,
        mandatory_information_keys={"event_name"},
    ),
    sample_success_payload={
        "event_name": "checkout_completed",
        "recorded": True,
        "timestamp": 1725496400,
    },
    simulated_errors=[],
    compatible_predecessors=[],
    compatible_successors=[],
)


ANALYTICS_TOOLS: List[ToolContract] = [
    QUERY_METRICS,
    GENERATE_SUMMARY_REPORT,
    TRACK_CUSTOM_EVENT,
]
