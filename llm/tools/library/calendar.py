"""
Calendar & Scheduling Domain Tool Contracts: 3 Production-grade scheduling schemas,
event creation, reschedule updates, and agenda lookup.
"""

from typing import List
from ..contract import (
    ArgumentProvenance,
    BehavioralPolicy,
    RecoveryAction,
    SimulatedError,
    ToolContract,
)


CREATE_CALENDAR_EVENT = ToolContract(
    name="create_calendar_event",
    domain="calendar",
    description="Schedule a new calendar meeting or event with designated start/end timestamps and participants.",
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Event headline or meeting summary (e.g. 'Engineering Sync').",
            },
            "start_time": {
                "type": "string",
                "description": "ISO-8601 start timestamp (e.g. '2026-09-10T14:00:00Z').",
            },
            "end_time": {
                "type": "string",
                "description": "ISO-8601 end timestamp (e.g. '2026-09-10T14:30:00Z').",
            },
            "attendees": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of participant email addresses.",
            },
            "location": {
                "type": "string",
                "description": "Optional physical room or virtual link (e.g. 'Google Meet').",
            },
        },
        "required": ["title", "start_time", "end_time"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "title": ArgumentProvenance.USER_EXPLICIT,
            "start_time": ArgumentProvenance.USER_EXPLICIT,
            "end_time": ArgumentProvenance.USER_EXPLICIT,
            "attendees": ArgumentProvenance.USER_EXPLICIT,
            "location": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"title", "start_time", "end_time"},
    ),
    sample_success_payload={
        "event_id": "evt_991820zk",
        "title": "Engineering Sync",
        "start_time": "2026-09-10T14:00:00Z",
        "end_time": "2026-09-10T15:00:00Z",
        "status": "confirmed",
        "meet_link": "https://meet.google.com/abc-defg-hij",
    },
    simulated_errors=[
        SimulatedError(
            status_code=400,
            error_code="INVALID_TIME_RANGE",
            message="End time must occur after start time.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["list_calendar_events"],
    compatible_successors=["update_calendar_event", "send_email"],
)


UPDATE_CALENDAR_EVENT = ToolContract(
    name="update_calendar_event",
    domain="calendar",
    description="Reschedule or change participant details on an existing calendar event.",
    parameters={
        "type": "object",
        "properties": {
            "event_id": {
                "type": "string",
                "description": "Identifier of the event to reschedule (e.g. evt_991820zk).",
            },
            "new_start_time": {
                "type": "string",
                "description": "Optional updated ISO start timestamp.",
            },
            "new_end_time": {
                "type": "string",
                "description": "Optional updated ISO end timestamp.",
            },
            "title": {
                "type": "string",
                "description": "Optional updated title.",
            },
        },
        "required": ["event_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "event_id": ArgumentProvenance.EITHER,
            "new_start_time": ArgumentProvenance.USER_EXPLICIT,
            "new_end_time": ArgumentProvenance.USER_EXPLICIT,
            "title": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="update",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"event_id"},
    ),
    sample_success_payload={
        "event_id": "evt_991820zk",
        "updated": True,
        "new_start_time": "2026-09-10T15:00:00Z",
        "status": "rescheduled",
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="EVENT_NOT_FOUND",
            message="No calendar event exists with ID 'evt_unknown'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["list_calendar_events", "create_calendar_event"],
    compatible_successors=[],
)


LIST_CALENDAR_EVENTS = ToolContract(
    name="list_calendar_events",
    domain="calendar",
    description="List scheduled events and meetings within a date-time window.",
    parameters={
        "type": "object",
        "properties": {
            "start_date": {
                "type": "string",
                "description": "Beginning of query window (ISO date, e.g. '2026-09-10').",
            },
            "end_date": {
                "type": "string",
                "description": "End of query window (ISO date, e.g. '2026-09-11').",
            },
        },
        "required": ["start_date", "end_date"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "start_date": ArgumentProvenance.USER_EXPLICIT,
            "end_date": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"start_date", "end_date"},
    ),
    sample_success_payload={
        "events": [
            {
                "event_id": "evt_991820zk",
                "title": "Engineering Sync",
                "start": "2026-09-10T14:00:00Z",
                "end": "2026-09-10T14:30:00Z",
            }
        ],
        "count": 1,
    },
    simulated_errors=[],
    compatible_predecessors=[],
    compatible_successors=["update_calendar_event", "create_calendar_event"],
)


CALENDAR_TOOLS: List[ToolContract] = [
    CREATE_CALENDAR_EVENT,
    UPDATE_CALENDAR_EVENT,
    LIST_CALENDAR_EVENTS,
]
