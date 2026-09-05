"""
Database & SQL Domain Tool Contracts: 6 Production-grade database management schemas,
safety rules, SQL execution, and schema inspection.
"""

from typing import List
from ..contract import (
    ArgumentProvenance,
    BehavioralPolicy,
    RecoveryAction,
    SimulatedError,
    ToolContract,
)


EXECUTE_SQL_QUERY = ToolContract(
    name="execute_sql_query",
    domain="database",
    description="Execute a safe, read-only SQL query against the database (e.g. SELECT statements with LIMIT).",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The exact SQL SELECT query string to execute (e.g. 'SELECT id, email FROM users LIMIT 10').",
            },
            "timeout_seconds": {
                "type": "integer",
                "description": "Optional execution timeout in seconds (default: 30).",
            },
        },
        "required": ["query"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "query": ArgumentProvenance.EITHER,
            "timeout_seconds": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"query"},
    ),
    sample_success_payload={
        "columns": ["id", "email", "created_at"],
        "rows": [
            [101, "alice@example.com", "2026-08-15T10:00:00Z"],
            [102, "bob@example.com", "2026-08-16T11:30:00Z"],
        ],
        "row_count": 2,
        "execution_time_ms": 14.2,
    },
    simulated_errors=[
        SimulatedError(
            status_code=400,
            error_code="SQL_SYNTAX_ERROR",
            message="Syntax error near 'WHER': unrecognized keyword.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
        SimulatedError(
            status_code=403,
            error_code="WRITE_QUERY_FORBIDDEN",
            message="Execute SQL tool strictly disallows write statements (DROP, UPDATE, DELETE). Use dedicated write tools.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
    compatible_predecessors=["describe_table"],
    compatible_successors=[],
)


DESCRIBE_TABLE = ToolContract(
    name="describe_table",
    domain="database",
    description="Inspect the schema definition of a table, including column names, data types, primary keys, and foreign keys.",
    parameters={
        "type": "object",
        "properties": {
            "table_name": {
                "type": "string",
                "description": "Name of the database table to describe (e.g. 'customers', 'orders').",
            },
        },
        "required": ["table_name"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "table_name": ArgumentProvenance.EITHER,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"table_name"},
    ),
    sample_success_payload={
        "table": "customers",
        "primary_key": "id",
        "columns": [
            {"name": "id", "type": "INTEGER", "nullable": False},
            {"name": "email", "type": "VARCHAR(255)", "nullable": False},
            {"name": "status", "type": "VARCHAR(50)", "nullable": True},
            {"name": "created_at", "type": "TIMESTAMP", "nullable": False},
        ],
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="TABLE_NOT_FOUND",
            message="Table 'users_archive' does not exist in schema 'public'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=[],
    compatible_successors=["execute_sql_query", "insert_record", "get_record_by_id"],
)


GET_RECORD_BY_ID = ToolContract(
    name="get_record_by_id",
    domain="database",
    description="Fetch a single record from a database table by its unique primary key ID.",
    parameters={
        "type": "object",
        "properties": {
            "table_name": {
                "type": "string",
                "description": "Database table name (e.g. 'orders', 'users').",
            },
            "record_id": {
                "type": "string",
                "description": "The primary key identifier of the record to retrieve.",
            },
        },
        "required": ["table_name", "record_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "table_name": ArgumentProvenance.EITHER,
            "record_id": ArgumentProvenance.EITHER,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"table_name", "record_id"},
    ),
    sample_success_payload={
        "table": "orders",
        "found": True,
        "record": {
            "id": "ord_99182",
            "customer_id": "cus_9x8a7b",
            "total_cents": 8900,
            "status": "completed",
        },
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="RECORD_NOT_FOUND",
            message="No record found in 'orders' with ID 'ord_99999'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=[],
    compatible_successors=["update_record"],
)


INSERT_RECORD = ToolContract(
    name="insert_record",
    domain="database",
    description="Insert a new row into a specified database table.",
    parameters={
        "type": "object",
        "properties": {
            "table_name": {
                "type": "string",
                "description": "The target table name to insert into.",
            },
            "data": {
                "type": "object",
                "description": "Key-value dictionary mapping column names to their insertion values.",
            },
        },
        "required": ["table_name", "data"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "table_name": ArgumentProvenance.EITHER,
            "data": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"table_name", "data"},
    ),
    sample_success_payload={
        "table": "customers",
        "inserted_id": 104,
        "status": "success",
    },
    simulated_errors=[
        SimulatedError(
            status_code=409,
            error_code="UNIQUE_CONSTRAINT_VIOLATION",
            message="Key (email)=(alice@example.com) already exists.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
        SimulatedError(
            status_code=400,
            error_code="COLUMN_DOES_NOT_EXIST",
            message="Column 'phone_num' does not exist in table 'customers'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["describe_table"],
    compatible_successors=["get_record_by_id"],
)


UPDATE_RECORD = ToolContract(
    name="update_record",
    domain="database",
    description="Update fields on an existing database row identified by its record ID.",
    parameters={
        "type": "object",
        "properties": {
            "table_name": {
                "type": "string",
                "description": "The database table containing the record.",
            },
            "record_id": {
                "type": "string",
                "description": "The primary key identifier of the record to update.",
            },
            "updates": {
                "type": "object",
                "description": "Key-value dictionary containing the updated column values.",
            },
        },
        "required": ["table_name", "record_id", "updates"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "table_name": ArgumentProvenance.EITHER,
            "record_id": ArgumentProvenance.EITHER,
            "updates": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="update",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"table_name", "record_id", "updates"},
    ),
    sample_success_payload={
        "table": "customers",
        "record_id": "104",
        "updated_fields": ["status"],
        "status": "success",
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="RECORD_NOT_FOUND",
            message="No record found with ID '104' in table 'customers'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["get_record_by_id"],
    compatible_successors=["get_record_by_id"],
)


COUNT_RECORDS = ToolContract(
    name="count_records",
    domain="database",
    description="Count total rows matching optional filter criteria in a database table.",
    parameters={
        "type": "object",
        "properties": {
            "table_name": {
                "type": "string",
                "description": "The database table to count records from.",
            },
            "where_conditions": {
                "type": "object",
                "description": "Optional dictionary of column-value equality filters (e.g. {'status': 'active'}).",
            },
        },
        "required": ["table_name"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "table_name": ArgumentProvenance.EITHER,
            "where_conditions": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"table_name"},
    ),
    sample_success_payload={
        "table": "orders",
        "total_matching": 1542,
    },
    simulated_errors=[],
    compatible_predecessors=[],
    compatible_successors=["execute_sql_query"],
)


DATABASE_TOOLS: List[ToolContract] = [
    EXECUTE_SQL_QUERY,
    DESCRIBE_TABLE,
    GET_RECORD_BY_ID,
    INSERT_RECORD,
    UPDATE_RECORD,
    COUNT_RECORDS,
]
