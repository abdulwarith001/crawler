"""
Nigerian Commercial Industry Tool Packs (15 stateful tools across 7 dedicated domains):
- food_delivery (3): search_local_vendors, assign_delivery_rider, issue_order_compensation
- logistics (2): quote_shipping_rate, book_waybill_pickup
- healthcare (2): check_hmo_coverage, book_specialist_session
- edtech (2): generate_study_quiz, grade_student_submission
- real_estate (2): search_property_listings, log_maintenance_ticket
- hr_payroll (2): compute_nigeria_payroll, submit_leave_request
- travel_events (2): search_flights_or_stays, verify_event_ticket
"""

from typing import Dict, List
from ..contract import (
    ArgumentProvenance,
    BehavioralPolicy,
    RecoveryAction,
    SimulatedError,
    ToolContract,
)


# ─── 1. Food Delivery & Quick Commerce ────────────────────────────────────────

SEARCH_LOCAL_VENDORS = ToolContract(
    name="search_local_vendors",
    domain="food_delivery",
    description="Search local food or grocery vendors by dish/item and neighborhood in Nigeria, returning menu prices in kobo (100 kobo = 1 NGN), branch, availability (is_open, opens_at, closes_at), and ETA.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Dish or item requested (e.g. amala, jollof rice, shawarma)."},
            "location": {"type": "string", "description": "Neighborhood or city (e.g. Ogijo, Lekki, Ikeja, Yaba, Wuse)."},
            "max_price_kobo": {"type": "integer", "description": "Optional max price in kobo (100 kobo = 1 NGN)."},
            "open_only": {"type": "boolean", "description": "Optional flag; if true, return only currently open vendors."},
        },
        "required": ["query", "location"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "query": ArgumentProvenance.EITHER,
            "location": ArgumentProvenance.EITHER,
            "max_price_kobo": ArgumentProvenance.EITHER,
            "open_only": ArgumentProvenance.EITHER,
        },
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"query", "location"},
    ),
    sample_success_payload={
        "query": "amala",
        "location": "Ogijo",
        "currency": "NGN",
        "total_count": 2,
        "open_count": 1,
        "closed_count": 1,
        "earliest_reopen": None,
        "vendors": [
            {
                "vendor_id": "vnd_101",
                "name": "Iya Basira Amala Spot",
                "branch": "Ogijo Main",
                "item": "amala",
                "price_kobo": 350000,
                "is_open": True,
                "opens_at": "07:00",
                "closes_at": "22:00",
                "eta_minutes": 25,
            },
            {
                "vendor_id": "vnd_102",
                "name": "Buka Express",
                "branch": "Ogijo Junction",
                "item": "amala",
                "price_kobo": 480000,
                "is_open": False,
                "opens_at": "08:00",
                "closes_at": "23:00",
                "eta_minutes": None,
            },
        ],
    },
    simulated_errors=[
        SimulatedError(status_code=404, error_code="NO_VENDORS_IN_AREA", message="No open vendors found matching query in that location.", expected_recovery=RecoveryAction.REPORT_FAILURE),
    ],
)

ASSIGN_DELIVERY_RIDER = ToolContract(
    name="assign_delivery_rider",
    domain="food_delivery",
    description="Assign or reassign a dispatch rider to a food/commerce order and return live ETA.",
    parameters={
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "Order ID (e.g. ord_501)."},
            "pickup_zone": {"type": "string", "description": "Pickup neighborhood (e.g. Ikeja, Lekki, Ogijo)."},
            "priority": {"type": "string", "enum": ["standard", "express"]},
        },
        "required": ["order_id", "pickup_zone"],
    },
    policy=BehavioralPolicy(
        provenance_rules={"order_id": ArgumentProvenance.EITHER, "pickup_zone": ArgumentProvenance.EITHER, "priority": ArgumentProvenance.EITHER},
        side_effect="update",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"order_id", "pickup_zone"},
    ),
    sample_success_payload={"order_id": "ord_501", "rider_id": "rdr_221", "rider_name": "Musa Abdullahi", "eta_minutes": 18, "status": "dispatched"},
    simulated_errors=[
        SimulatedError(status_code=409, error_code="NO_RIDERS_AVAILABLE", message="All riders in the pickup zone are currently busy.", expected_recovery=RecoveryAction.RETRY),
    ],
)

ISSUE_ORDER_COMPENSATION = ToolContract(
    name="issue_order_compensation",
    domain="food_delivery",
    description="Issue a wallet credit or partial NGN refund (in kobo; 100 kobo = 1 NGN) for a delayed or incomplete delivery order.",
    parameters={
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "Affected order ID."},
            "reason": {"type": "string", "enum": ["late_delivery", "missing_item", "wrong_item", "damaged_packaging"]},
            "compensation_kobo": {"type": "integer", "description": "Credit amount in kobo (100 kobo = 1 NGN)."},
        },
        "required": ["order_id", "reason", "compensation_kobo"],
    },
    policy=BehavioralPolicy(
        provenance_rules={"order_id": ArgumentProvenance.EITHER, "reason": ArgumentProvenance.EITHER, "compensation_kobo": ArgumentProvenance.EITHER},
        side_effect="create",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"order_id", "reason", "compensation_kobo"},
    ),
    sample_success_payload={"order_id": "ord_501", "currency": "NGN", "compensation_kobo": 150000, "status": "credited"},
    simulated_errors=[
        SimulatedError(status_code=400, error_code="EXCEEDS_COMPENSATION_CAP", message="Requested compensation exceeds automatic policy limit.", expected_recovery=RecoveryAction.REPORT_FAILURE),
    ],
)


# ─── 2. Logistics, Dispatch & Freight ─────────────────────────────────────────

QUOTE_SHIPPING_RATE = ToolContract(
    name="quote_shipping_rate",
    domain="logistics",
    description="Calculate an intrastate, interstate, or international delivery rate in kobo (100 kobo = 1 NGN) by origin, destination, and weight_kg.",
    parameters={
        "type": "object",
        "properties": {
            "origin_city": {"type": "string", "description": "Origin city (e.g. Lagos, Abuja, Port Harcourt)."},
            "destination_city": {"type": "string", "description": "Destination city (e.g. Abuja, Ibadan, London)."},
            "weight_kg": {"type": "number", "description": "Parcel weight in kilograms."},
            "service_tier": {"type": "string", "enum": ["same_day", "next_day", "standard", "international_express"]},
        },
        "required": ["origin_city", "destination_city", "weight_kg"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "origin_city": ArgumentProvenance.EITHER,
            "destination_city": ArgumentProvenance.EITHER,
            "weight_kg": ArgumentProvenance.EITHER,
            "service_tier": ArgumentProvenance.EITHER,
        },
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"origin_city", "destination_city", "weight_kg"},
    ),
    sample_success_payload={"origin_city": "Lagos", "destination_city": "Abuja", "weight_kg": 2.5, "currency": "NGN", "quote_kobo": 850000, "estimated_days": 2},
    simulated_errors=[
        SimulatedError(status_code=400, error_code="INVALID_WEIGHT", message="weight_kg must be greater than 0.", expected_recovery=RecoveryAction.ASK_USER),
    ],
)

BOOK_WAYBILL_PICKUP = ToolContract(
    name="book_waybill_pickup",
    domain="logistics",
    description="Create a waybill tracking number and schedule a dispatch pickup for a parcel.",
    parameters={
        "type": "object",
        "properties": {
            "sender_phone": {"type": "string", "description": "Sender phone number."},
            "pickup_address": {"type": "string", "description": "Full pickup address."},
            "destination_city": {"type": "string", "description": "Destination city."},
            "weight_kg": {"type": "number", "description": "Parcel weight in kg."},
        },
        "required": ["sender_phone", "pickup_address", "destination_city", "weight_kg"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "sender_phone": ArgumentProvenance.EITHER,
            "pickup_address": ArgumentProvenance.EITHER,
            "destination_city": ArgumentProvenance.EITHER,
            "weight_kg": ArgumentProvenance.EITHER,
        },
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"sender_phone", "pickup_address", "destination_city", "weight_kg"},
    ),
    sample_success_payload={"waybill_id": "WB-NG-77401", "status": "pickup_scheduled", "destination_city": "Abuja"},
    simulated_errors=[
        SimulatedError(status_code=400, error_code="UNSERVICEABLE_ZONE", message="Pickup address is outside supported courier zones.", expected_recovery=RecoveryAction.REPORT_FAILURE),
    ],
)


# ─── 3. Healthcare & Mental Health ────────────────────────────────────────────

CHECK_HMO_COVERAGE = ToolContract(
    name="check_hmo_coverage",
    domain="healthcare",
    description="Verify a patient's Nigerian HMO policy eligibility, covered procedure, and copay amount in kobo (100 kobo = 1 NGN).",
    parameters={
        "type": "object",
        "properties": {
            "enrollee_id": {"type": "string", "description": "Patient HMO enrollee ID (e.g. HMO-REL-4401)."},
            "procedure_code": {"type": "string", "enum": ["therapy_session", "general_consult", "lab_panel", "dental_cleaning", "maternity_visit"]},
        },
        "required": ["enrollee_id", "procedure_code"],
    },
    policy=BehavioralPolicy(
        provenance_rules={"enrollee_id": ArgumentProvenance.EITHER, "procedure_code": ArgumentProvenance.EITHER},
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"enrollee_id", "procedure_code"},
    ),
    sample_success_payload={"enrollee_id": "HMO-REL-4401", "procedure_code": "therapy_session", "covered": True, "currency": "NGN", "copay_kobo": 250000, "auth_code": "AUTH-9921"},
    simulated_errors=[
        SimulatedError(status_code=404, error_code="ENROLLEE_NOT_FOUND", message="No active HMO policy found for enrollee_id.", expected_recovery=RecoveryAction.REPORT_FAILURE),
    ],
)

BOOK_SPECIALIST_SESSION = ToolContract(
    name="book_specialist_session",
    domain="healthcare",
    description="Book a telemedicine or therapy consultation slot with an assigned specialist.",
    parameters={
        "type": "object",
        "properties": {
            "patient_id": {"type": "string", "description": "Patient ID."},
            "specialty": {"type": "string", "enum": ["clinical_psychology", "general_practice", "pediatrics", "psychiatry", "counseling"]},
            "preferred_date": {"type": "string", "description": "ISO date YYYY-MM-DD."},
            "channel": {"type": "string", "enum": ["video", "audio", "chat"]},
        },
        "required": ["patient_id", "specialty", "preferred_date"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "patient_id": ArgumentProvenance.EITHER,
            "specialty": ArgumentProvenance.EITHER,
            "preferred_date": ArgumentProvenance.EITHER,
            "channel": ArgumentProvenance.EITHER,
        },
        side_effect="create",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"patient_id", "specialty", "preferred_date"},
    ),
    sample_success_payload={"booking_id": "ses_3301", "specialist": "Dr. Sade Olawale", "specialty": "clinical_psychology", "date": "2026-12-28", "status": "confirmed"},
    simulated_errors=[
        SimulatedError(status_code=409, error_code="SLOT_UNAVAILABLE", message="No specialist slot available on the requested date.", expected_recovery=RecoveryAction.ASK_USER),
    ],
)


# ─── 4. EdTech & Study Platforms ──────────────────────────────────────────────

GENERATE_STUDY_QUIZ = ToolContract(
    name="generate_study_quiz",
    domain="edtech",
    description="Generate structured practice quiz questions for a student by subject, exam_type (WAEC, JAMB, University), and difficulty.",
    parameters={
        "type": "object",
        "properties": {
            "subject": {"type": "string", "description": "Subject or topic (e.g. Physics, Economics, Python)."},
            "exam_type": {"type": "string", "enum": ["WAEC", "JAMB", "University", "Professional"]},
            "num_questions": {"type": "integer", "description": "Number of questions (1-20)."},
        },
        "required": ["subject", "exam_type", "num_questions"],
    },
    policy=BehavioralPolicy(
        provenance_rules={"subject": ArgumentProvenance.EITHER, "exam_type": ArgumentProvenance.EITHER, "num_questions": ArgumentProvenance.EITHER},
        side_effect="create",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"subject", "exam_type", "num_questions"},
    ),
    sample_success_payload={"quiz_id": "qz_109", "subject": "Economics", "exam_type": "JAMB", "num_questions": 5, "status": "ready"},
    simulated_errors=[
        SimulatedError(status_code=400, error_code="INVALID_QUESTION_COUNT", message="num_questions must be between 1 and 20.", expected_recovery=RecoveryAction.ASK_USER),
    ],
)

GRADE_STUDENT_SUBMISSION = ToolContract(
    name="grade_student_submission",
    domain="edtech",
    description="Grade a student's quiz or assignment submission against the rubric and return score percentage and feedback.",
    parameters={
        "type": "object",
        "properties": {
            "student_id": {"type": "string", "description": "Student ID."},
            "quiz_id": {"type": "string", "description": "Quiz or assignment ID."},
            "submitted_answer": {"type": "string", "description": "Student's submitted answer text or choice."},
        },
        "required": ["student_id", "quiz_id", "submitted_answer"],
    },
    policy=BehavioralPolicy(
        provenance_rules={"student_id": ArgumentProvenance.EITHER, "quiz_id": ArgumentProvenance.EITHER, "submitted_answer": ArgumentProvenance.EITHER},
        side_effect="create",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"student_id", "quiz_id", "submitted_answer"},
    ),
    sample_success_payload={"student_id": "stu_204", "quiz_id": "qz_109", "score_pct": 85.0, "passed": True, "feedback": "Correct core concept; include one numerical example."},
    simulated_errors=[
        SimulatedError(status_code=404, error_code="QUIZ_NOT_FOUND", message="No quiz rubric found for quiz_id.", expected_recovery=RecoveryAction.REPORT_FAILURE),
    ],
)


# ─── 5. Real Estate & Property Management ─────────────────────────────────────

SEARCH_PROPERTY_LISTINGS = ToolContract(
    name="search_property_listings",
    domain="real_estate",
    description="Search Nigerian rental apartments or shortlets by neighborhood, bedrooms, and max_budget_kobo (100 kobo = 1 NGN).",
    parameters={
        "type": "object",
        "properties": {
            "area": {"type": "string", "description": "Neighborhood or city (e.g. Yaba, Lekki Phase 1, Gwarinpa, Surulere)."},
            "listing_type": {"type": "string", "enum": ["annual_rent", "shortlet", "commercial_office"]},
            "bedrooms": {"type": "integer", "description": "Number of bedrooms."},
            "max_budget_kobo": {"type": "integer", "description": "Maximum rent/rate in kobo (100 kobo = 1 NGN)."},
        },
        "required": ["area", "listing_type", "bedrooms"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "area": ArgumentProvenance.EITHER,
            "listing_type": ArgumentProvenance.EITHER,
            "bedrooms": ArgumentProvenance.EITHER,
            "max_budget_kobo": ArgumentProvenance.EITHER,
        },
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"area", "listing_type", "bedrooms"},
    ),
    sample_success_payload={"area": "Yaba", "listing_type": "annual_rent", "currency": "NGN", "matches": [{"listing_id": "prop_401", "bedrooms": 2, "price_kobo": 250000000}]},
    simulated_errors=[
        SimulatedError(status_code=404, error_code="NO_LISTINGS_FOUND", message="No properties match those criteria.", expected_recovery=RecoveryAction.REPORT_FAILURE),
    ],
)

LOG_MAINTENANCE_TICKET = ToolContract(
    name="log_maintenance_ticket",
    domain="real_estate",
    description="Log a tenant facility or estate maintenance issue (power/generator, plumbing, security, AC) and assign a technician.",
    parameters={
        "type": "object",
        "properties": {
            "unit_id": {"type": "string", "description": "Apartment or estate unit ID (e.g. UNIT-B12)."},
            "issue_category": {"type": "string", "enum": ["power_generator", "plumbing", "air_conditioning", "security", "general"]},
            "description": {"type": "string", "description": "Short summary of the fault."},
        },
        "required": ["unit_id", "issue_category", "description"],
    },
    policy=BehavioralPolicy(
        provenance_rules={"unit_id": ArgumentProvenance.EITHER, "issue_category": ArgumentProvenance.EITHER, "description": ArgumentProvenance.EITHER},
        side_effect="create",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"unit_id", "issue_category", "description"},
    ),
    sample_success_payload={"ticket_id": "mnt_701", "unit_id": "UNIT-B12", "issue_category": "power_generator", "status": "assigned", "sla_hours": 4},
    simulated_errors=[
        SimulatedError(status_code=404, error_code="UNIT_NOT_FOUND", message="Unit ID not registered in estate directory.", expected_recovery=RecoveryAction.ASK_USER),
    ],
)


# ─── 6. HR, Payroll & Agency Operations ───────────────────────────────────────

COMPUTE_NIGERIA_PAYROLL = ToolContract(
    name="compute_nigeria_payroll",
    domain="hr_payroll",
    description="Calculate monthly Nigerian gross-to-net salary breakdown in kobo (100 kobo = 1 NGN) including employee pension (8%), NHF (2.5%), and PAYE tax.",
    parameters={
        "type": "object",
        "properties": {
            "employee_id": {"type": "string", "description": "Employee ID (e.g. emp_101)."},
            "gross_monthly_kobo": {"type": "integer", "description": "Gross monthly salary in kobo (e.g. 50000000 for 500,000 NGN)."},
            "include_nhf": {"type": "boolean", "description": "Whether to deduct 2.5% National Housing Fund."},
        },
        "required": ["employee_id", "gross_monthly_kobo"],
    },
    policy=BehavioralPolicy(
        provenance_rules={"employee_id": ArgumentProvenance.EITHER, "gross_monthly_kobo": ArgumentProvenance.EITHER, "include_nhf": ArgumentProvenance.EITHER},
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"employee_id", "gross_monthly_kobo"},
    ),
    sample_success_payload={
        "employee_id": "emp_101",
        "currency": "NGN",
        "gross_monthly_kobo": 50000000,
        "pension_employee_kobo": 4000000,
        "nhf_kobo": 1250000,
        "paye_tax_kobo": 6200000,
        "net_pay_kobo": 38550000,
    },
    simulated_errors=[
        SimulatedError(status_code=400, error_code="INVALID_SALARY", message="gross_monthly_kobo must be positive.", expected_recovery=RecoveryAction.ASK_USER),
    ],
)

SUBMIT_LEAVE_REQUEST = ToolContract(
    name="submit_leave_request",
    domain="hr_payroll",
    description="Check an employee's leave balance and submit an annual, sick, or compassionate leave request.",
    parameters={
        "type": "object",
        "properties": {
            "employee_id": {"type": "string", "description": "Employee ID."},
            "leave_type": {"type": "string", "enum": ["annual", "sick", "compassionate", "maternity_paternity"]},
            "days_requested": {"type": "integer", "description": "Number of working days requested."},
            "start_date": {"type": "string", "description": "Start date YYYY-MM-DD."},
        },
        "required": ["employee_id", "leave_type", "days_requested", "start_date"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "employee_id": ArgumentProvenance.EITHER,
            "leave_type": ArgumentProvenance.EITHER,
            "days_requested": ArgumentProvenance.EITHER,
            "start_date": ArgumentProvenance.EITHER,
        },
        side_effect="create",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"employee_id", "leave_type", "days_requested", "start_date"},
    ),
    sample_success_payload={"request_id": "lv_801", "employee_id": "emp_101", "days_requested": 5, "remaining_balance_days": 10, "status": "submitted"},
    simulated_errors=[
        SimulatedError(status_code=409, error_code="INSUFFICIENT_LEAVE_BALANCE", message="Requested days exceed remaining leave balance.", expected_recovery=RecoveryAction.REPORT_FAILURE),
    ],
)


# ─── 7. Travel, Hospitality & Events ──────────────────────────────────────────

SEARCH_FLIGHTS_OR_STAYS = ToolContract(
    name="search_flights_or_stays",
    domain="travel_events",
    description="Search Nigerian domestic flights (e.g. LOS to ABV) or hotel stays with fares in kobo (100 kobo = 1 NGN).",
    parameters={
        "type": "object",
        "properties": {
            "booking_type": {"type": "string", "enum": ["flight", "hotel"]},
            "origin": {"type": "string", "description": "Origin airport/city (for flights) or city (for hotels)."},
            "destination": {"type": "string", "description": "Destination airport/city (e.g. ABV, LOS, PHC)."},
            "check_in_date": {"type": "string", "description": "Travel or check-in date YYYY-MM-DD."},
        },
        "required": ["booking_type", "destination", "check_in_date"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "booking_type": ArgumentProvenance.EITHER,
            "origin": ArgumentProvenance.EITHER,
            "destination": ArgumentProvenance.EITHER,
            "check_in_date": ArgumentProvenance.EITHER,
        },
        side_effect="read",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"booking_type", "destination", "check_in_date"},
    ),
    sample_success_payload={"booking_type": "flight", "destination": "ABV", "currency": "NGN", "options": [{"option_id": "flt_201", "carrier": "Air Peace", "price_kobo": 14500000}]},
    simulated_errors=[
        SimulatedError(status_code=404, error_code="NO_AVAILABILITY", message="No available flights or rooms for the selected date.", expected_recovery=RecoveryAction.ASK_USER),
    ],
)

VERIFY_EVENT_TICKET = ToolContract(
    name="verify_event_ticket",
    domain="travel_events",
    description="Validate an event ticket reference code, check check-in status, and return tier details.",
    parameters={
        "type": "object",
        "properties": {
            "ticket_code": {"type": "string", "description": "Event ticket reference (e.g. TIX-LAG-9001)."},
            "mark_checked_in": {"type": "boolean", "description": "Whether to mark the attendee as checked in."},
        },
        "required": ["ticket_code"],
    },
    policy=BehavioralPolicy(
        provenance_rules={"ticket_code": ArgumentProvenance.EITHER, "mark_checked_in": ArgumentProvenance.EITHER},
        side_effect="update",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"ticket_code"},
    ),
    sample_success_payload={"ticket_code": "TIX-LAG-9001", "event_name": "Lagos Tech Summit", "tier": "VIP", "valid": True, "checked_in": True},
    simulated_errors=[
        SimulatedError(status_code=404, error_code="TICKET_NOT_FOUND", message="Ticket reference is invalid or cancelled.", expected_recovery=RecoveryAction.REPORT_FAILURE),
    ],
)


FOOD_DELIVERY_TOOLS: List[ToolContract] = [SEARCH_LOCAL_VENDORS, ASSIGN_DELIVERY_RIDER, ISSUE_ORDER_COMPENSATION]
LOGISTICS_TOOLS: List[ToolContract] = [QUOTE_SHIPPING_RATE, BOOK_WAYBILL_PICKUP]
HEALTHCARE_TOOLS: List[ToolContract] = [CHECK_HMO_COVERAGE, BOOK_SPECIALIST_SESSION]
EDTECH_TOOLS: List[ToolContract] = [GENERATE_STUDY_QUIZ, GRADE_STUDENT_SUBMISSION]
REAL_ESTATE_TOOLS: List[ToolContract] = [SEARCH_PROPERTY_LISTINGS, LOG_MAINTENANCE_TICKET]
HR_PAYROLL_TOOLS: List[ToolContract] = [COMPUTE_NIGERIA_PAYROLL, SUBMIT_LEAVE_REQUEST]
TRAVEL_EVENTS_TOOLS: List[ToolContract] = [SEARCH_FLIGHTS_OR_STAYS, VERIFY_EVENT_TICKET]

INDUSTRY_DOMAIN_MAP: Dict[str, List[ToolContract]] = {
    "food_delivery": FOOD_DELIVERY_TOOLS,
    "logistics": LOGISTICS_TOOLS,
    "healthcare": HEALTHCARE_TOOLS,
    "edtech": EDTECH_TOOLS,
    "real_estate": REAL_ESTATE_TOOLS,
    "hr_payroll": HR_PAYROLL_TOOLS,
    "travel_events": TRAVEL_EVENTS_TOOLS,
}

INDUSTRY_PACK_TOOLS: List[ToolContract] = [
    tool for tools in INDUSTRY_DOMAIN_MAP.values() for tool in tools
]
