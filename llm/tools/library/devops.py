"""
DevOps & Systems Domain Tool Contracts: 5 Production-grade infrastructure schemas,
service health, log retrieval, process management, and metrics.
"""

from typing import List
from ..contract import (
    ArgumentProvenance,
    BehavioralPolicy,
    RecoveryAction,
    SimulatedError,
    ToolContract,
)


GET_SERVICE_LOGS = ToolContract(
    name="get_service_logs",
    domain="devops",
    description="Fetch recent execution logs for an application or container service.",
    parameters={
        "type": "object",
        "properties": {
            "service_name": {
                "type": "string",
                "description": "Identifier of the target service (e.g. 'api-gateway', 'payment-worker', 'postgres').",
            },
            "lines": {
                "type": "integer",
                "description": "Number of log lines to tail (default: 50, max: 500).",
            },
            "log_level": {
                "type": "string",
                "enum": ["DEBUG", "INFO", "WARN", "ERROR", "FATAL"],
                "description": "Minimum log severity filter.",
            },
        },
        "required": ["service_name"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "service_name": ArgumentProvenance.USER_EXPLICIT,
            "lines": ArgumentProvenance.USER_EXPLICIT,
            "log_level": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"service_name"},
    ),
    sample_success_payload={
        "service": "api-gateway",
        "total_lines": 2,
        "logs": [
            "2026-09-05T00:10:02Z [INFO] HTTP GET /health 200 OK (2ms)",
            "2026-09-05T00:10:15Z [WARN] Upstream latency spike detected on payment-worker (420ms)",
        ],
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="SERVICE_NOT_FOUND",
            message="No active service named 'auth-v3'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=[],
    compatible_successors=["restart_service", "check_endpoint_health"],
)


CHECK_ENDPOINT_HEALTH = ToolContract(
    name="check_endpoint_health",
    domain="devops",
    description="Send an HTTP ping to inspect response status and latency of a service health endpoint.",
    parameters={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Target HTTP(S) URL to probe (e.g. 'https://api.internal/health').",
            },
            "timeout_ms": {
                "type": "integer",
                "description": "HTTP timeout in milliseconds (default: 5000).",
            },
        },
        "required": ["url"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "url": ArgumentProvenance.USER_EXPLICIT,
            "timeout_ms": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"url"},
    ),
    sample_success_payload={
        "url": "https://api.internal/health",
        "status_code": 200,
        "latency_ms": 18.5,
        "status": "healthy",
    },
    simulated_errors=[],
    compatible_predecessors=["restart_service"],
    compatible_successors=["get_service_logs", "restart_service"],
)


RESTART_SERVICE = ToolContract(
    name="restart_service",
    domain="devops",
    description="Trigger a rolling or graceful restart of an infrastructure daemon or container.",
    parameters={
        "type": "object",
        "properties": {
            "service_name": {
                "type": "string",
                "description": "Service name to restart.",
            },
            "graceful": {
                "type": "boolean",
                "description": "Whether to allow existing connections to drain (default: true).",
            },
        },
        "required": ["service_name"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "service_name": ArgumentProvenance.USER_EXPLICIT,
            "graceful": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="destructive",
        is_idempotent=True,
        retry_safe=False,
        mandatory_information_keys={"service_name"},
    ),
    sample_success_payload={
        "service": "payment-worker",
        "restart_initiated": True,
        "draining_seconds": 15,
        "status": "restarting",
    },
    simulated_errors=[
        SimulatedError(
            status_code=403,
            error_code="PERMISSION_DENIED",
            message="Caller does not have deployment role to restart 'core-database'.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
    compatible_predecessors=["get_service_logs", "check_endpoint_health"],
    compatible_successors=["check_endpoint_health", "get_service_logs"],
)


GET_SYSTEM_METRICS = ToolContract(
    name="get_system_metrics",
    domain="devops",
    description="Query CPU, RAM, or Disk utilization percentages across node instances.",
    parameters={
        "type": "object",
        "properties": {
            "metric_type": {
                "type": "string",
                "enum": ["cpu", "memory", "disk", "network_io"],
                "description": "Resource metric category to query.",
            },
            "time_window": {
                "type": "string",
                "enum": ["5m", "15m", "1h", "24h"],
                "description": "Lookback time window (default: '15m').",
            },
        },
        "required": ["metric_type"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "metric_type": ArgumentProvenance.USER_EXPLICIT,
            "time_window": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"metric_type"},
    ),
    sample_success_payload={
        "metric": "cpu",
        "average_pct": 34.2,
        "peak_pct": 78.9,
        "status": "nominal",
    },
    simulated_errors=[],
    compatible_predecessors=[],
    compatible_successors=["list_active_processes"],
)


LIST_ACTIVE_PROCESSES = ToolContract(
    name="list_active_processes",
    domain="devops",
    description="Inspect top running processes sorted by CPU or memory consumption.",
    parameters={
        "type": "object",
        "properties": {
            "sort_by": {
                "type": "string",
                "enum": ["cpu", "memory", "pid"],
                "description": "Sorting metric key.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum processes to list (default: 5).",
            },
        },
        "required": [],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "sort_by": ArgumentProvenance.USER_EXPLICIT,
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
        "processes": [
            {"pid": 1421, "name": "node", "cpu_pct": 14.5, "memory_mb": 450},
            {"pid": 892, "name": "postgres", "cpu_pct": 8.1, "memory_mb": 1200},
        ],
    },
    simulated_errors=[],
    compatible_predecessors=["get_system_metrics"],
    compatible_successors=[],
)


DEVOPS_TOOLS: List[ToolContract] = [
    GET_SERVICE_LOGS,
    CHECK_ENDPOINT_HEALTH,
    RESTART_SERVICE,
    GET_SYSTEM_METRICS,
    LIST_ACTIVE_PROCESSES,
]
