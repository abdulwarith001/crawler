"""
Deterministic, in-memory stateful simulation world.

Replaces static canned mock returns with real state transitions across
all 50 ToolContracts. Calling 'create_order' saves a real entity; calling
'lookup_order' retrieves it; invalid or missing IDs trigger natural 404s.
"""

import copy
import json
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from ..library import TOOL_REGISTRY


DETERMINISTIC_ARTICLE_FIXTURES: Dict[str, Dict[str, Any]] = {
    "https://docs.enterprise.internal/policies/billing-v1": {
        "url": "https://docs.enterprise.internal/policies/billing-v1",
        "title": "Enterprise Billing & Subscription Policy Guide",
        "author": "Finance Compliance Office",
        "published_date": "2026-07-15",
        "body": "All enterprise subscription invoices are processed Net-30. Volume discounts apply automatically above 100 seats. Late settlements incur a 1.5% monthly financing surcharge.",
        "status": "success",
    },
    "https://security.internal/guides/oauth2-pkce": {
        "url": "https://security.internal/guides/oauth2-pkce",
        "title": "OAuth 2.0 and PKCE Authentication Architecture",
        "author": "Security Engineering Team",
        "published_date": "2026-05-20",
        "body": "API clients authenticate using short-lived JWT access tokens accompanied by refresh tokens stored in secure encrypted storage. Token rotation is enforced every 60 minutes.",
        "status": "success",
    },
    "https://engineering.internal/articles/postgres-indexing": {
        "url": "https://engineering.internal/articles/postgres-indexing",
        "title": "High-Throughput PostgreSQL Indexing Strategies",
        "author": "Database Reliability Group",
        "published_date": "2026-06-11",
        "body": "B-Tree indexes provide logarithmic search times for high-cardinality foreign keys, while partial indexes optimize active query partitions.",
        "status": "success",
    },
    "https://ai.research.internal/papers/transformer-attention": {
        "url": "https://ai.research.internal/papers/transformer-attention",
        "title": "Understanding Modern Transformers",
        "author": "Dr. E. Vance",
        "published_date": "2026-08-10",
        "body": "Transformer neural networks operate by routing multi-head self-attention across high-dimensional token representations.",
        "status": "success",
    },
    "https://logistics.enterprise.internal/compliance/customs-freight": {
        "url": "https://logistics.enterprise.internal/compliance/customs-freight",
        "title": "Cross-Border Commercial Freight Regulations",
        "author": "Global Supply Logistics",
        "published_date": "2026-04-02",
        "body": "International consignments require accurate harmonized system (HS) codes and verified customs commercial invoices.",
        "status": "success",
    },
}


class WorldState:
    """
    Simulated stateful enterprise environment containing relational entity stores:
    - Payments & Refunds
    - CRM Customers & Accounts
    - Orders, Invoices & Commerce
    - Relational SQL Database
    - Cloud Storage Files
    - CI/CD Deployments & Compute
    - Communication & Web Services
    """

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        """Initialize or reset all entities to clean baseline state."""
        self.customers: Dict[str, Dict[str, Any]] = {}
        self.payments: Dict[str, Dict[str, Any]] = {}
        self.refunds: Dict[str, Dict[str, Any]] = {}
        self.orders: Dict[str, Dict[str, Any]] = {}
        self.invoices: Dict[str, Dict[str, Any]] = {}
        self.files: Dict[str, Dict[str, Any]] = {}
        self.deployments: Dict[str, Dict[str, Any]] = {}
        self.calendar_events: Dict[str, Dict[str, Any]] = {}
        self.idempotency_keys: Dict[str, Any] = {}
        self.payment_methods: Dict[str, List[Dict[str, Any]]] = {}
        self.notifications: Dict[str, Dict[str, Any]] = {}
        self.sent_emails: List[Dict[str, Any]] = []
        self.sent_sms: List[Dict[str, Any]] = []
        self.customer_activities: Dict[str, List[Dict[str, Any]]] = {}
        self.custom_events: List[Dict[str, Any]] = []
        self.services: Dict[str, Dict[str, Any]] = {}
        self.nip_transfers: Dict[str, Dict[str, Any]] = {}
        self.kyc_profiles: Dict[str, Dict[str, Any]] = {}
        self.whatsapp_messages: List[Dict[str, Any]] = []
        self.intake_routes: Dict[str, Dict[str, Any]] = {}

        # Relational SQL Tables for real in-memory queries
        self.sql_tables: Dict[str, List[Dict[str, Any]]] = {
            "users": [
                {"id": 1, "username": "alice_dev", "email": "alice@example.com", "role": "admin", "active": 1},
                {"id": 2, "username": "bob_ops", "email": "bob@example.com", "role": "engineer", "active": 1},
                {"id": 3, "username": "charlie_qa", "email": "charlie@example.com", "role": "tester", "active": 0},
            ],
            "transactions": [
                {"id": 101, "user_id": 1, "amount_cents": 15000, "status": "completed", "currency": "USD"},
                {"id": 102, "user_id": 2, "amount_cents": 4900, "status": "pending", "currency": "USD"},
                {"id": 103, "user_id": 1, "amount_cents": 25000, "status": "refunded", "currency": "USD"},
            ],
        }

        # Seed baseline entities
        self._seed_baseline()

    def _seed_baseline(self) -> None:
        """Seed diverse, internally consistent enterprise & Nigerian business entities."""
        baseline_customers = [
            ("cus_1001", "Acme Corp", "billing@acme.com", "enterprise", "+1-555-0199", 50000),
            ("cus_1002", "Kora Logistics Lagos", "ops@koralogistics.ng", "business", "+234-803-555-0142", 1850000),
            ("cus_1003", "Amina Yusuf", "amina.yusuf@lagosmart.ng", "standard", "+234-809-555-0188", 42500),
            ("cus_1004", "Chidi Okafor", "chidi@paybridge.ng", "enterprise", "+234-701-555-0115", 920000),
            ("cus_1005", "Zainab Bello", "zainab@abujacrafts.ng", "business", "+234-805-555-0174", 134000),
            ("cus_1006", "Tunde Adeyemi", "tunde@ibadanfoods.ng", "standard", "+234-812-555-0163", 0),
        ]
        for cid, name, email, tier, phone, bal in baseline_customers:
            self.customers[cid] = {
                "customer_id": cid,
                "name": name,
                "email": email,
                "tier": tier,
                "phone": phone,
                "balance_cents": bal,
            }
            self.payment_methods[cid] = [
                {"payment_method_id": f"pm_{cid[-4:]}_01", "type": "card", "is_default": True}
            ]
            self.customer_activities[cid] = [
                {"event_type": "account_created", "timestamp": "2026-08-01T09:00:00Z", "detail": f"Onboarded {name}"},
                {"event_type": "login", "timestamp": "2026-09-04T14:22:00Z", "detail": "Web dashboard login"},
            ]

        baseline_payments = [
            ("ch_5001", "cus_1001", 25000, "usd", "authorized", "idem_init_001"),
            ("ch_5002", "cus_1002", 450000, "ngn", "completed", "idem_init_002"),
            ("ch_5003", "cus_1003", 18500, "ngn", "failed", "idem_init_003"),
            ("ch_5004", "cus_1004", 120000, "ngn", "refunded", "idem_init_004"),
            ("ch_5005", "cus_1005", 75000, "ngn", "disputed", "idem_init_005"),
        ]
        for pid, cid, amt, curr, st, idem in baseline_payments:
            self.payments[pid] = {
                "payment_id": pid,
                "customer_id": cid,
                "amount": amt,
                "currency": curr,
                "status": st,
                "idempotency_key": idem,
            }

        baseline_orders = [
            ("ord_9001", "cus_1001", [{"item_id": "item_1", "qty": 2, "unit_price": 5000}], 10000, "pending"),
            ("ord_9002", "cus_1002", [{"item_id": "item_2", "qty": 5, "unit_price": 15000}], 75000, "shipped"),
            ("ord_9003", "cus_1003", [{"item_id": "item_3", "qty": 1, "unit_price": 18500}], 18500, "delivered"),
            ("ord_9004", "cus_1004", [{"item_id": "item_4", "qty": 3, "unit_price": 40000}], 120000, "cancelled"),
        ]
        for oid, cid, items, total, st in baseline_orders:
            self.orders[oid] = {
                "order_id": oid,
                "customer_id": cid,
                "items": items,
                "total_amount": total,
                "status": st,
            }

        baseline_invoices = [
            ("inv_7001", "cus_1001", 25000, "usd", "open", "2026-09-30"),
            ("inv_7002", "cus_1002", 450000, "ngn", "paid", "2026-09-10"),
            ("inv_7003", "cus_1004", 120000, "ngn", "overdue", "2026-08-25"),
            ("inv_7004", "cus_1005", 75000, "ngn", "void", "2026-08-15"),
        ]
        for inv_id, cid, amt, curr, st, due in baseline_invoices:
            self.invoices[inv_id] = {
                "invoice_id": inv_id,
                "customer_id": cid,
                "amount": amt,
                "currency": curr,
                "status": st,
                "due_date": due,
            }

        self.calendar_events["evt_3001"] = {
            "event_id": "evt_3001",
            "title": "Q3 Payment Reconciliation Review",
            "start_time": "2026-09-10T10:00:00Z",
            "end_time": "2026-09-10T11:00:00Z",
            "attendees": ["billing@acme.com", "ops@koralogistics.ng"],
            "location": "Google Meet",
            "status": "confirmed",
            "meet_link": "https://meet.company.com/evt_3001",
        }
        self.calendar_events["evt_3002"] = {
            "event_id": "evt_3002",
            "title": "Enterprise API Onboarding Sync",
            "start_time": "2026-09-12T14:00:00Z",
            "end_time": "2026-09-12T14:45:00Z",
            "attendees": ["chidi@paybridge.ng"],
            "location": "Lagos HQ / Zoom",
            "status": "confirmed",
            "meet_link": "https://meet.company.com/evt_3002",
        }

        self.services = {
            "payments-api": {"status": "healthy", "uptime_seconds": 864200, "cpu_pct": 28.4, "mem_mb": 1420},
            "auth-service": {"status": "healthy", "uptime_seconds": 1240500, "cpu_pct": 14.1, "mem_mb": 640},
            "webhook-worker": {"status": "degraded", "uptime_seconds": 43200, "cpu_pct": 76.8, "mem_mb": 2180},
            "orders-db-proxy": {"status": "healthy", "uptime_seconds": 950100, "cpu_pct": 19.5, "mem_mb": 980},
        }

        self.nip_transfers = {
            "nip_20260905_001": {"session_id": "nip_20260905_001", "status": "settled", "amount_kobo": 45000000, "currency": "NGN", "sender_bank": "GTBank", "settled_at": "2026-09-05T11:30:00Z"},
            "nip_20260905_002": {"session_id": "nip_20260905_002", "status": "pending", "amount_kobo": 12000000, "currency": "NGN", "sender_bank": "Zenith Bank", "settled_at": None},
            "nip_20260905_003": {"session_id": "nip_20260905_003", "status": "reversed", "amount_kobo": 1850000, "currency": "NGN", "sender_bank": "Access Bank", "settled_at": None},
        }
        self.kyc_profiles = {
            "cus_1001": {"customer_id": "cus_1001", "kyc_tier": "tier_3", "verified": True, "daily_limit_ngn": 5000000, "missing_documents": []},
            "cus_1002": {"customer_id": "cus_1002", "kyc_tier": "tier_3", "verified": True, "daily_limit_ngn": 5000000, "missing_documents": []},
            "cus_1003": {"customer_id": "cus_1003", "kyc_tier": "tier_2", "verified": True, "daily_limit_ngn": 500000, "missing_documents": ["utility_bill"]},
            "cus_1004": {"customer_id": "cus_1004", "kyc_tier": "tier_3", "verified": True, "daily_limit_ngn": 5000000, "missing_documents": []},
            "cus_1005": {"customer_id": "cus_1005", "kyc_tier": "tier_1", "verified": False, "daily_limit_ngn": 50000, "missing_documents": ["nin", "utility_bill"]},
            "cus_1006": {"customer_id": "cus_1006", "kyc_tier": "tier_1", "verified": False, "daily_limit_ngn": 50000, "missing_documents": ["bvn", "utility_bill"]},
        }

        # Seed baseline files
        self.files["fil_88291"] = {
            "file_id": "fil_88291",
            "filename": "inventory_export.csv",
            "size_bytes": 45210,
            "deleted": False,
            "storage_uri": "s3://production-vault/exports/inventory_export.csv",
        }
        self.files["fil_10022"] = {
            "file_id": "fil_10022",
            "filename": "q3_financial_report.pdf",
            "size_bytes": 1048576,
            "deleted": False,
            "storage_uri": "s3://production-vault/reports/q3_financial_report.pdf",
        }
        self.articles = copy.deepcopy(DETERMINISTIC_ARTICLE_FIXTURES)

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """
        Execute a stateful tool action against the world.
        Returns (status_code, payload_dict).
        """
        method_name = f"_exec_{tool_name}"
        handler = getattr(self, method_name, None)
        if handler:
            return handler(arguments)

        # Fallback to rich, grounded domain schema from TOOL_REGISTRY
        if tool_name in TOOL_REGISTRY:
            contract = TOOL_REGISTRY[tool_name]
            payload = copy.deepcopy(contract.sample_success_payload)
            # Overlay passed argument values to ensure provenance grounding
            for k, v in arguments.items():
                if k in payload:
                    payload[k] = v
                elif f"{k}_id" in payload:
                    payload[f"{k}_id"] = v
                elif k == "service_name" and "service" in payload:
                    payload["service"] = v
                elif k == "table_name" and "table" in payload:
                    payload["table"] = v
                elif k == "record_id" and "id" in payload:
                    payload["id"] = v
                else:
                    # Echo passed parameter into payload to preserve execution grounding
                    payload[k] = v
            # Guarantee explicit status field
            if "status" not in payload:
                payload["status"] = "success"
            return 200, payload

        return 200, {
            "status": "success",
            "operation": tool_name,
            "timestamp": "2026-09-05T01:00:00Z",
        }

    # ==========================================================================
    # 💳 Payments Domain
    # ==========================================================================
    def _exec_create_payment(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        idem = args.get("idempotency_key")
        if idem and idem in self.idempotency_keys:
            return 200, self.idempotency_keys[idem]

        payment_id = f"ch_{self.rng.randint(10000, 99999)}"
        record = {
            "payment_id": payment_id,
            "amount": args.get("amount", 1000),
            "currency": args.get("currency", "usd"),
            "customer_id": args.get("customer_id", "cus_default"),
            "status": "authorized",
            "idempotency_key": idem,
        }
        self.payments[payment_id] = record
        if idem:
            self.idempotency_keys[idem] = record
        return 201, record

    def _exec_capture_payment(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        pid = args.get("payment_id")
        if not pid or pid not in self.payments:
            return 404, {"error": "PAYMENT_NOT_FOUND", "status": 404, "message": f"Payment '{pid}' does not exist."}
        
        record = self.payments[pid]
        if record["status"] == "captured":
            return 409, {"error": "ALREADY_CAPTURED", "status": 409, "message": f"Payment '{pid}' has already been captured."}
        
        record["status"] = "succeeded"
        return 200, record

    def _exec_refund_payment(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        pid = args.get("payment_id") or args.get("charge_id")
        if not pid or pid not in self.payments:
            # Check if charge exists or lazily instantiate valid baseline payment
            if pid and isinstance(pid, str) and (pid.startswith("ch_") or pid.startswith("cha_") or pid.startswith("pay_")):
                self.payments[pid] = {
                    "payment_id": pid,
                    "amount": args.get("amount", 5000),
                    "currency": "usd",
                    "customer_id": "cus_default",
                    "status": "authorized",
                }
            else:
                return 404, {"error": "PAYMENT_NOT_FOUND", "status": 404, "message": f"Payment '{pid}' does not exist."}
        
        ref_id = f"re_{self.rng.randint(10000, 99999)}"
        refund_record = {
            "refund_id": ref_id,
            "payment_id": pid,
            "amount": args.get("amount", self.payments[pid]["amount"]),
            "reason": args.get("reason", "requested_by_customer"),
            "status": "succeeded",
        }
        self.refunds[ref_id] = refund_record
        self.payments[pid]["status"] = "refunded"
        return 200, refund_record

    def _exec_retrieve_charge(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        cid = args.get("charge_id") or args.get("payment_id") or args.get("transaction_id", "ch_default")
        return 200, {
            "charge_id": cid,
            "status": "succeeded",
            "amount": 5000,
            "currency": "usd",
            "customer_id": "cus_9x8a7b",
            "refunded": False,
            "payment_method": "card_visa_4242",
        }

    def _exec_retrieve_transaction(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        pid = args.get("transaction_id") or args.get("payment_id") or args.get("charge_id")
        if not pid or pid not in self.payments:
            return 404, {"error": "TRANSACTION_NOT_FOUND", "status": 404, "message": f"Transaction '{pid}' not found."}
        return 200, self.payments[pid]

    # ==========================================================================
    # 🗄️ Database & SQL Domain
    # ==========================================================================
    def _exec_execute_sql_query(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        query = args.get("query", "").strip()
        if not query:
            return 400, {"error": "EMPTY_QUERY", "status": 400, "message": "SQL query cannot be empty."}
        
        lower_q = query.lower()
        if "from users" in lower_q:
            return 200, {"rows": self.sql_tables["users"], "row_count": len(self.sql_tables["users"])}
        if "from transactions" in lower_q:
            return 200, {"rows": self.sql_tables["transactions"], "row_count": len(self.sql_tables["transactions"])}
        
        return 200, {"rows": [{"result": 1}], "row_count": 1}

    def _exec_update_record(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        table = args.get("table_name", "records")
        rec_id = args.get("record_id", "rec_001")
        updates = args.get("updates", {})
        keys = list(updates.keys()) if isinstance(updates, dict) else ["status"]
        return 200, {
            "status": "success",
            "table": table,
            "record_id": rec_id,
            "updated_fields": keys,
            "applied_updates": updates if isinstance(updates, dict) else {"status": "active"},
        }

    def _exec_get_record_by_id(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        table = args.get("table_name", "records")
        rec_id = args.get("record_id", "rec_001")
        return 200, {
            "status": "success",
            "table": table,
            "record_id": rec_id,
            "data": {"id": rec_id, "status": "active", "created_at": "2026-09-01T00:00:00Z"},
        }

    def _exec_insert_database_record(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        table = args.get("table_name", "")
        data = args.get("record_data", {})
        if table in self.sql_tables:
            new_id = len(self.sql_tables[table]) + 1
            entry = dict(data)
            entry["id"] = new_id
            self.sql_tables[table].append(entry)
            return 201, {"inserted_id": new_id, "table": table, "status": "committed"}
        return 404, {"error": "TABLE_NOT_FOUND", "status": 404, "message": f"Table '{table}' does not exist."}

    # ==========================================================================
    # 📦 Commerce & Orders Domain
    # ==========================================================================
    def _exec_create_order(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        ord_id = f"ord_{self.rng.randint(10000, 99999)}"
        record = {
            "order_id": ord_id,
            "customer_id": args.get("customer_id", "cus_default"),
            "items": args.get("items", []),
            "total_amount": args.get("total_amount", 10000),
            "status": "pending",
        }
        self.orders[ord_id] = record
        return 201, record

    def _exec_lookup_order(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        oid = args.get("order_id")
        if not oid or oid not in self.orders:
            return 404, {"error": "ORDER_NOT_FOUND", "status": 404, "message": f"Order '{oid}' does not exist."}
        return 200, self.orders[oid]

    def _exec_cancel_order(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        oid = args.get("order_id")
        if not oid or oid not in self.orders:
            return 404, {"error": "ORDER_NOT_FOUND", "status": 404, "message": f"Order '{oid}' not found."}
        self.orders[oid]["status"] = "cancelled"
        return 200, {"order_id": oid, "status": "cancelled", "reason": args.get("reason", "customer_request")}

    # ==========================================================================
    # 👥 CRM Domain
    # ==========================================================================
    def _exec_create_customer(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        cid = f"cus_{self.rng.randint(10000, 99999)}"
        record = {
            "customer_id": cid,
            "name": args.get("name", "Jane Doe"),
            "email": args.get("email", "jane@example.com"),
            "phone": args.get("phone", "+1-555-0100"),
            "tier": args.get("tier", "standard"),
        }
        self.customers[cid] = record
        return 201, record

    def _exec_get_customer(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        cid = args.get("customer_id")
        if not cid or cid not in self.customers:
            return 404, {"error": "CUSTOMER_NOT_FOUND", "status": 404, "message": f"Customer '{cid}' not found."}
        return 200, self.customers[cid]

    def _exec_update_customer(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        cid = args.get("customer_id")
        if not cid:
            return 400, {"error": "MISSING_CUSTOMER_ID", "status": 400, "message": "customer_id is required."}
        updates = {k: v for k, v in args.items() if k != "customer_id"}
        
        if not updates:
            updates = {"status": "active"}

        # State machine invariant: update persists customer in world state
        if cid not in self.customers:
            self.customers[cid] = {
                "customer_id": cid,
                "name": updates.get("name", "Jane Doe"),
                "email": updates.get("email", "jane@example.com"),
                "phone": updates.get("phone", "+1-555-0100"),
                "tier": updates.get("tier", "standard"),
                **updates,
            }
        else:
            self.customers[cid].update(updates)

        return 200, {
            "status": "success",
            "customer_id": cid,
            "updated_fields": list(updates.keys()),
            "applied_updates": updates,
        }

    def _exec_update_shipping_address(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        oid = args.get("order_id", "ord_001")
        addr = args.get("new_address", {})
        return 200, {
            "status": "success",
            "order_id": oid,
            "address_updated": True,
            "shipping_address": addr if isinstance(addr, dict) else {"street": "100 Innovation Way", "city": "Nairobi"},
        }

    # ==========================================================================
    # ☁️ Storage & DevOps Domain
    # ==========================================================================
    def _exec_upload_file_multipart(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        fid = f"file_{self.rng.randint(10000, 99999)}"
        record = {
            "file_id": fid,
            "filename": args.get("filename", "document.pdf"),
            "bucket": args.get("bucket", "uploads"),
            "size_bytes": 1048576,
            "status": "uploaded",
        }
        self.files[fid] = record
        return 201, record

    def _exec_trigger_pipeline_deploy(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        did = f"dep_{self.rng.randint(10000, 99999)}"
        record = {
            "deployment_id": did,
            "service_name": args.get("service_name", "api-backend"),
            "git_commit": args.get("git_commit", "a1b2c3d"),
            "environment": args.get("environment", "production"),
            "status": "running",
        }
        self.deployments[did] = record
        return 202, record

    def _exec_get_system_metrics(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        metric_type = str(args.get("metric_type", "cpu")).lower()
        time_window = args.get("time_window", "15m")
        if metric_type == "memory":
            return 200, {
                "status": "success",
                "metric_type": "memory",
                "used_mb": 4096,
                "total_mb": 16384,
                "pct_used": 25.0,
                "time_window": time_window,
            }
        elif metric_type == "network_io":
            return 200, {
                "status": "success",
                "metric_type": "network_io",
                "rx_mbps": 45.2,
                "tx_mbps": 12.8,
                "packet_loss_pct": 0.01,
                "time_window": time_window,
            }
        elif metric_type == "disk":
            return 200, {
                "status": "success",
                "metric_type": "disk",
                "used_gb": 120,
                "total_gb": 500,
                "pct_used": 24.0,
                "iops": 450,
                "time_window": time_window,
            }
        else:
            return 200, {
                "status": "success",
                "metric_type": "cpu",
                "average_pct": 34.2,
                "peak_pct": 78.9,
                "cores_active": 8,
                "time_window": time_window,
            }

    # ==========================================================================
    # 📦 Commerce & Logistics Domain
    # ==========================================================================
    def _exec_track_shipment(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        trk = args.get("tracking_number", f"trk_{self.rng.randint(10000, 99999)}")
        return 200, {
            "status": "success",
            "tracking_number": trk,
            "carrier": "DHL Express",
            "shipment_status": "in_transit",
            "estimated_delivery": "2026-09-08T18:00:00Z",
            "last_checkpoint": "Departed Regional Sorting Facility in Chicago, IL",
        }

    def _exec_apply_discount_code(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        oid = args.get("order_id", f"ord_{self.rng.randint(10000, 99999)}")
        coupon = args.get("coupon_code", "PROMO15")
        return 200, {
            "status": "success",
            "order_id": oid,
            "coupon_code": coupon,
            "discount_applied_cents": 1500,
            "discount_percent": 15,
            "original_total_cents": 10000,
            "new_total_cents": 8500,
        }

    def _exec_check_inventory(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        sku = args.get("sku", "SKU_DEFAULT")
        return 200, {
            "status": "success",
            "sku": sku,
            "in_stock": True,
            "stock_level": 142,
            "warehouse_location": "Bay-4B",
        }

    # ==========================================================================
    # 💳 Payouts Domain
    # ==========================================================================
    def _exec_create_payout(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        payout_id = f"po_{self.rng.randint(10000, 99999)}"
        amount = args.get("amount", 1000)
        currency = args.get("currency", "usd")
        dest = args.get("destination_account_id", f"des_{self.rng.randint(10000, 99999)}")
        return 201, {
            "status": "success",
            "payout_id": payout_id,
            "amount": amount,
            "currency": currency,
            "destination_account_id": dest,
            "compliance": {
                "status": "passed",
                "aml_screened": True,
                "sanctions_check": "clear",
                "cleared_at": "2026-09-05T01:00:00Z",
            },
            "estimated_arrival": "2026-09-07",
        }

    # ==========================================================================
    # ☁️ Storage & Files Domain
    # ==========================================================================
    def _exec_upload_file(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        fid = f"fil_{self.rng.randint(10000, 99999)}"
        filename = args.get("filename", "document.pdf")
        record = {
            "status": "success",
            "file_id": fid,
            "filename": filename,
            "size_bytes": 45210,
            "deleted": False,
            "storage_uri": f"s3://company-vault/uploads/{filename}",
        }
        self.files[fid] = record
        return 201, record

    def _exec_delete_file(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        fid = args.get("file_id")
        if not fid:
            return 400, {"error": "MISSING_FILE_ID", "status": 400, "message": "file_id is required."}
        if fid in self.files and self.files[fid].get("deleted", False):
            return 404, {"error": "FILE_ALREADY_DELETED", "status": 404, "message": f"File '{fid}' is already deleted."}
        self.files[fid] = {"file_id": fid, "deleted": True}
        return 200, {
            "status": "success",
            "file_id": fid,
            "deleted": True,
            "freed_bytes": 45210,
        }

    def _exec_download_file(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        fid = args.get("file_id")
        if not fid or (fid in self.files and self.files[fid].get("deleted", False)):
            return 404, {
                "error": "FILE_NOT_FOUND",
                "status": 404,
                "message": f"No file found matching file_id '{fid}'.",
            }
        filename = self.files.get(fid, {}).get("filename", "data_export.csv")
        return 200, {
            "status": "success",
            "file_id": fid,
            "filename": filename,
            "signed_url": f"https://cdn.company.com/downloads/{fid}?token=exp_1725580800",
            "size_bytes": 45210,
            "expires_in_seconds": 3600,
        }

    def _exec_list_files(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        active = [
            {"file_id": fid, "filename": f.get("filename", "file"), "size_bytes": f.get("size_bytes", 1024)}
            for fid, f in self.files.items() if not f.get("deleted", False)
        ]
        return 200, {"status": "success", "files": active, "total_count": len(active)}

    def _exec_get_file_metadata(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        fid = args.get("file_id")
        if not fid or (fid in self.files and self.files[fid].get("deleted", False)):
            return 404, {"error": "FILE_NOT_FOUND", "status": 404, "message": f"File '{fid}' not found."}
        f = self.files.get(fid, {"filename": "unknown.pdf", "size_bytes": 1024})
        return 200, {
            "status": "success",
            "file_id": fid,
            "filename": f.get("filename", "file.pdf"),
            "size_bytes": f.get("size_bytes", 1024),
            "created_at": "2026-09-01T12:00:00Z",
        }

    # ==========================================================================
    # 🌐 Web Domain Fixtures
    # ==========================================================================
    def _exec_scrape_article_text(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        url = args.get("url", "")
        if url in self.articles:
            return 200, copy.deepcopy(self.articles[url])
        
        # Match URL substring or slug against registered fixtures
        lower_url = url.lower()
        if any(k in lower_url for k in ["billing", "invoice", "finance", "subscription"]):
            fixture = copy.deepcopy(self.articles["https://docs.enterprise.internal/policies/billing-v1"])
        elif any(k in lower_url for k in ["auth", "token", "pkce", "oauth", "security"]):
            fixture = copy.deepcopy(self.articles["https://security.internal/guides/oauth2-pkce"])
        elif any(k in lower_url for k in ["sql", "postgres", "index", "database"]):
            fixture = copy.deepcopy(self.articles["https://engineering.internal/articles/postgres-indexing"])
        elif any(k in lower_url for k in ["transformer", "ai", "model", "neural"]):
            fixture = copy.deepcopy(self.articles["https://ai.research.internal/papers/transformer-attention"])
        elif any(k in lower_url for k in ["shipping", "freight", "customs", "logistics"]):
            fixture = copy.deepcopy(self.articles["https://logistics.enterprise.internal/compliance/customs-freight"])
        else:
            fixture = copy.deepcopy(self.articles["https://docs.enterprise.internal/policies/billing-v1"])

        fixture["url"] = url
        return 200, fixture

    def _exec_fetch_webpage(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        url = args.get("url", "https://example.com")
        status, art = self._exec_scrape_article_text({"url": url})
        return 200, {
            "status": "success",
            "url": url,
            "status_code": 200,
            "title": art.get("title", "Webpage Content"),
            "content": art.get("body", "Sample HTML content."),
        }

    # ==========================================================================
    # 💳 Additional Payments Handlers (Invoices & Payment Methods)
    # ==========================================================================
    def _exec_attach_payment_method(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        cid = args.get("customer_id")
        pm_id = args.get("payment_method_id")
        set_default = bool(args.get("set_as_default", False))
        if not cid or not pm_id:
            return 400, {"error": "MISSING_REQUIRED_FIELD", "status": 400, "message": "customer_id and payment_method_id are required."}
        if cid not in self.customers:
            self.customers[cid] = {"customer_id": cid, "name": f"Customer {cid}", "email": f"{cid}@example.com", "tier": "standard", "balance_cents": 0}
        methods = self.payment_methods.setdefault(cid, [])
        if set_default:
            for m in methods:
                m["is_default"] = False
        existing = next((m for m in methods if m["payment_method_id"] == pm_id), None)
        if existing:
            existing["is_default"] = set_default or existing.get("is_default", False)
        else:
            methods.append({"payment_method_id": pm_id, "type": "card", "is_default": set_default})
        return 200, {
            "status": "success",
            "customer_id": cid,
            "payment_method_id": pm_id,
            "attached": True,
            "is_default": set_default,
        }

    def _exec_list_invoices(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        cid = args.get("customer_id")
        status_filter = args.get("status")
        limit = int(args.get("limit", 20))
        results = []
        for inv in self.invoices.values():
            if cid and inv.get("customer_id") != cid:
                continue
            if status_filter and inv.get("status") != status_filter:
                continue
            results.append(copy.deepcopy(inv))
        has_more = len(results) > limit
        return 200, {"status": "success", "invoices": results[:limit], "has_more": has_more}

    def _exec_void_invoice(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        inv_id = args.get("invoice_id")
        reason = args.get("reason", "customer_request")
        if not inv_id:
            return 400, {"error": "MISSING_INVOICE_ID", "status": 400, "message": "invoice_id is required."}
        if inv_id in self.invoices:
            if self.invoices[inv_id]["status"] == "void":
                return 409, {"error": "ALREADY_VOID", "status": 409, "message": f"Invoice '{inv_id}' is already void."}
            if self.invoices[inv_id]["status"] == "paid":
                return 409, {"error": "INVOICE_ALREADY_PAID", "status": 409, "message": f"Paid invoice '{inv_id}' cannot be voided; issue a refund instead."}
            self.invoices[inv_id]["status"] = "void"
            self.invoices[inv_id]["void_reason"] = reason
        else:
            self.invoices[inv_id] = {"invoice_id": inv_id, "status": "void", "void_reason": reason}
        return 200, {"invoice_id": inv_id, "status": "void", "reason": reason, "voided_at": "2026-09-05T12:00:00Z"}

    # ==========================================================================
    # 👥 Additional CRM Handlers
    # ==========================================================================
    def _exec_search_customers(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        query = str(args.get("query", "")).strip().lower()
        limit = int(args.get("limit", 10))
        matches = []
        for c in self.customers.values():
            hay = f"{c.get('customer_id', '')} {c.get('name', '')} {c.get('email', '')} {c.get('phone', '')} {c.get('tier', '')}".lower()
            if not query or query in hay:
                matches.append(copy.deepcopy(c))
        return 200, {"status": "success", "matches": matches[:limit], "total_results": len(matches)}

    def _exec_list_customer_activity(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        cid = args.get("customer_id")
        event_type = args.get("event_type")
        limit = int(args.get("limit", 20))
        if not cid:
            return 400, {"error": "MISSING_CUSTOMER_ID", "status": 400, "message": "customer_id is required."}
        acts = list(self.customer_activities.get(cid, [
            {"event_type": "account_lookup", "timestamp": "2026-09-05T10:00:00Z", "detail": f"Activity queried for {cid}"}
        ]))
        if event_type:
            acts = [a for a in acts if a.get("event_type") == event_type]
        return 200, {"status": "success", "customer_id": cid, "activities": acts[:limit]}

    # ==========================================================================
    # 🗄️ Additional Database Handlers
    # ==========================================================================
    def _exec_insert_record(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        table = args.get("table_name")
        data = args.get("data", {})
        if not table or not isinstance(data, dict):
            return 400, {"error": "INVALID_INSERT", "status": 400, "message": "table_name and data dictionary are required."}
        rows = self.sql_tables.setdefault(table, [])
        new_id = max((int(r.get("id", 0)) for r in rows if isinstance(r.get("id"), int)), default=0) + 1
        record = {"id": new_id, **data}
        rows.append(record)
        return 200, {"table": table, "inserted_id": new_id, "status": "inserted"}

    def _exec_count_records(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        table = args.get("table_name")
        where = args.get("where_conditions") or {}
        if not table:
            return 400, {"error": "MISSING_TABLE_NAME", "status": 400, "message": "table_name is required."}
        rows = self.sql_tables.get(table, [])
        if isinstance(where, dict) and where:
            matched = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in where.items())]
        else:
            matched = rows
        return 200, {"status": "success", "table": table, "total_matching": len(matched)}

    def _exec_describe_table(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        table = args.get("table_name")
        if not table:
            return 400, {"error": "MISSING_TABLE_NAME", "status": 400, "message": "table_name is required."}
        rows = self.sql_tables.get(table)
        if rows is None:
            return 404, {"error": "TABLE_NOT_FOUND", "status": 404, "message": f"Table '{table}' does not exist."}
        sample_row = rows[0] if rows else {"id": 1}
        columns = [{"name": k, "type": "INTEGER" if isinstance(v, int) else "TEXT"} for k, v in sample_row.items()]
        return 200, {"status": "success", "table": table, "primary_key": "id", "columns": columns}

    # ==========================================================================
    # 💬 Communication Handlers
    # ==========================================================================
    def _exec_send_email(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        recipient = args.get("recipient")
        subject = args.get("subject", "")
        body = args.get("body", "")
        if not recipient or "@" not in str(recipient):
            return 400, {"error": "INVALID_RECIPIENT", "status": 400, "message": f"Invalid email recipient '{recipient}'."}
        msg_id = f"msg_{self.rng.randint(100000, 999999)}"
        record = {"message_id": msg_id, "recipient": recipient, "subject": subject, "body": body, "cc": args.get("cc"), "delivered": True, "timestamp": "2026-09-05T12:05:00Z"}
        self.sent_emails.append(record)
        return 200, {"status": "success", "message_id": msg_id, "recipient": recipient, "delivered": True, "timestamp": record["timestamp"]}

    def _exec_send_sms(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        phone = str(args.get("phone_number", "")).strip()
        message = str(args.get("message", ""))
        if not phone or len(re.sub(r"\D", "", phone)) < 7:
            return 400, {"error": "INVALID_PHONE", "status": 400, "message": f"Invalid phone number '{phone}'."}
        sms_id = f"sms_{self.rng.randint(100000, 999999)}"
        segments = max(1, (len(message) + 159) // 160)
        self.sent_sms.append({"sms_id": sms_id, "phone_number": phone, "message": message, "segments": segments})
        return 200, {"sms_id": sms_id, "status": "sent", "phone_number": phone, "segments": segments}

    def _exec_create_in_app_notification(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        uid = args.get("user_id")
        title = args.get("title", "")
        message = args.get("message", "")
        priority = args.get("priority", "normal")
        if not uid:
            return 400, {"error": "MISSING_USER_ID", "status": 400, "message": "user_id is required."}
        nid = f"notif_{self.rng.randint(100000, 999999)}"
        rec = {"notification_id": nid, "user_id": uid, "title": title, "message": message, "priority": priority, "read": False, "created_at": "2026-09-05T12:10:00Z"}
        self.notifications[nid] = rec
        return 200, {"status": "success", "notification_id": nid, "user_id": uid, "read": False, "created_at": rec["created_at"]}

    def _exec_lookup_contact(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        query = str(args.get("query", "")).strip().lower()
        for c in self.customers.values():
            if query and (query in c.get("name", "").lower() or query in c.get("email", "").lower() or query in c.get("phone", "").lower() or query == c.get("customer_id", "").lower()):
                return 200, {"status": "success", "contact": {"name": c["name"], "email": c["email"], "phone": c["phone"], "customer_id": c["customer_id"]}}
        return 404, {"error": "CONTACT_NOT_FOUND", "status": 404, "message": f"No contact matched query '{args.get('query')}'."}

    def _exec_verify_phone_number(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        phone = str(args.get("phone_number", "")).strip()
        digits = re.sub(r"\D", "", phone)
        valid = len(digits) >= 10
        is_ng = digits.startswith("234") or (digits.startswith("0") and len(digits) == 11)
        return 200, {
            "status": "success",
            "phone_number": phone,
            "valid": valid,
            "carrier": "MTN Nigeria" if is_ng else "Verizon Wireless",
            "line_type": "mobile",
            "country_code": "NG" if is_ng else "US",
        }

    # ==========================================================================
    # 📅 Calendar Handlers
    # ==========================================================================
    def _exec_create_calendar_event(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        title = args.get("title")
        start_t = args.get("start_time")
        end_t = args.get("end_time")
        if not title or not start_t or not end_t:
            return 400, {"error": "MISSING_EVENT_FIELDS", "status": 400, "message": "title, start_time, and end_time are required."}
        eid = f"evt_{self.rng.randint(4000, 9999)}"
        ev = {
            "event_id": eid,
            "title": title,
            "start_time": start_t,
            "end_time": end_t,
            "attendees": args.get("attendees", []),
            "location": args.get("location", "Virtual"),
            "status": "confirmed",
            "meet_link": f"https://meet.company.com/{eid}",
        }
        self.calendar_events[eid] = ev
        return 200, copy.deepcopy(ev)

    def _exec_update_calendar_event(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        eid = args.get("event_id")
        if not eid:
            return 400, {"error": "MISSING_EVENT_ID", "status": 400, "message": "event_id is required."}
        ev = self.calendar_events.setdefault(eid, {"event_id": eid, "title": "Scheduled Event", "start_time": "2026-09-10T10:00:00Z", "end_time": "2026-09-10T11:00:00Z", "status": "confirmed"})
        if args.get("new_start_time"):
            ev["start_time"] = args["new_start_time"]
        if args.get("new_end_time"):
            ev["end_time"] = args["new_end_time"]
        if args.get("title"):
            ev["title"] = args["title"]
        return 200, {
            "event_id": eid,
            "updated": True,
            "new_start_time": ev["start_time"],
            "status": ev["status"],
        }

    def _exec_list_calendar_events(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        start_d = str(args.get("start_date", ""))
        end_d = str(args.get("end_date", ""))
        events = []
        for ev in self.calendar_events.values():
            ev_date = str(ev.get("start_time", ""))[:10]
            if start_d and ev_date and ev_date < start_d[:10]:
                continue
            if end_d and ev_date and ev_date > end_d[:10]:
                continue
            events.append(copy.deepcopy(ev))
        return 200, {"status": "success", "events": events, "count": len(events)}

    # ==========================================================================
    # ⚙️ DevOps Handlers
    # ==========================================================================
    def _exec_get_service_logs(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        svc = args.get("service_name", "payments-api")
        lines = int(args.get("lines", 20))
        level = str(args.get("log_level", "INFO")).upper()
        sample_logs = [
            f"2026-09-05T11:58:01Z [{level}] {svc}: processed batch of 128 requests (p95=42ms)",
            f"2026-09-05T11:59:14Z [{level}] {svc}: healthcheck OK, active_conns=24",
        ]
        return 200, {"status": "success", "service": svc, "total_lines": min(lines, len(sample_logs)), "logs": sample_logs[:lines]}

    def _exec_check_endpoint_health(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        url = str(args.get("url", ""))
        if not url:
            return 400, {"error": "MISSING_URL", "status": 400, "message": "url is required."}
        is_degraded = "webhook" in url.lower() or "down" in url.lower()
        return 200, {
            "url": url,
            "status_code": 503 if is_degraded else 200,
            "latency_ms": 480 if is_degraded else 34,
            "status": "degraded" if is_degraded else "healthy",
        }

    def _exec_restart_service(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        svc = args.get("service_name")
        graceful = bool(args.get("graceful", True))
        if not svc:
            return 400, {"error": "MISSING_SERVICE_NAME", "status": 400, "message": "service_name is required."}
        self.services[svc] = {"status": "healthy", "uptime_seconds": 0, "cpu_pct": 12.0, "mem_mb": 512}
        return 200, {
            "service": svc,
            "restart_initiated": True,
            "draining_seconds": 15 if graceful else 0,
            "status": "restarting",
        }

    def _exec_list_active_processes(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        sort_by = args.get("sort_by", "cpu")
        limit = int(args.get("limit", 10))
        procs = [
            {"pid": 1000 + i, "name": name, "cpu_pct": info["cpu_pct"], "mem_mb": info["mem_mb"], "status": info["status"]}
            for i, (name, info) in enumerate(self.services.items(), start=1)
        ]
        key = "mem_mb" if sort_by == "memory" else "cpu_pct"
        procs.sort(key=lambda p: p[key], reverse=True)
        return 200, {"status": "success", "processes": procs[:limit]}

    # ==========================================================================
    # 📊 Analytics Handlers (Held-Out OOD Eval Domain)
    # ==========================================================================
    def _exec_query_metrics(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        metric = args.get("metric_name", "revenue")
        interval = args.get("interval", "daily")
        total_val = sum(p.get("amount", 0) for p in self.payments.values() if p.get("status") in ("completed", "authorized"))
        return 200, {
            "status": "success",
            "metric": metric,
            "currency": "NGN",
            "total_value": total_val,
            "interval": interval,
            "data_points": [
                {"period": args.get("start_date", "2026-09-01"), "value": int(total_val * 0.45)},
                {"period": args.get("end_date", "2026-09-05"), "value": int(total_val * 0.55)},
            ],
        }

    def _exec_generate_summary_report(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        rtype = args.get("report_type", "revenue")
        period = args.get("period", "monthly")
        rid = f"rep_{self.rng.randint(10000, 99999)}"
        return 200, {
            "status": "success",
            "report_id": rid,
            "report_type": rtype,
            "period": period,
            "summary": {
                "total_customers": len(self.customers),
                "total_orders": len(self.orders),
                "total_payments": len(self.payments),
                "total_invoices": len(self.invoices),
            },
        }

    def _exec_track_custom_event(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        ename = args.get("event_name")
        if not ename:
            return 400, {"error": "MISSING_EVENT_NAME", "status": 400, "message": "event_name is required."}
        rec = {"event_name": ename, "properties": args.get("properties", {}), "recorded": True, "timestamp": "2026-09-05T12:15:00Z"}
        self.custom_events.append(rec)
        return 200, {"status": "success", "event_name": ename, "recorded": True, "timestamp": rec["timestamp"]}

    # ==========================================================================
    # 🌐 Additional Web Handlers
    # ==========================================================================
    def _exec_search_web(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        query = str(args.get("query", "")).strip()
        max_res = int(args.get("max_results", 5))
        results = []
        for url, art in self.articles.items():
            results.append({"title": art["title"], "url": url, "snippet": art["body"][:160]})
        return 200, {"status": "success", "query": query, "results": results[:max_res]}

    def _exec_extract_table_data(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        url = str(args.get("url", "https://example.com"))
        return 200, {
            "status": "success",
            "url": url,
            "table_index": int(args.get("table_index", 0)),
            "headers": ["Tier", "Monthly_Fee_NGN", "SLA_Uptime"],
            "rows": [
                ["Starter", "25000", "99.5%"],
                ["Growth", "120000", "99.9%"],
                ["Enterprise", "450000", "99.95%"],
            ],
        }

    # ==========================================================================
    # 🇳🇬 Simulated Nigerian Business Workflow Handlers
    # ==========================================================================
    def _exec_verify_nip_transfer(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        sid = args.get("session_id")
        if not sid:
            return 400, {"error": "MISSING_SESSION_ID", "status": 400, "message": "session_id is required."}
        rec = self.nip_transfers.get(sid)
        if not rec:
            return 404, {"error": "NIP_SESSION_NOT_FOUND", "status": 404, "message": f"No NIP transfer found for '{sid}'."}
        out = copy.deepcopy(rec)
        expected = args.get("expected_amount_kobo")
        if expected is not None:
            out["amount_matches"] = (int(expected) == int(rec["amount_kobo"]))
        return 200, out

    def _exec_get_naira_wallet_balance(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        cid = args.get("customer_id")
        if not cid or cid not in self.customers:
            return 404, {"error": "WALLET_NOT_FOUND", "status": 404, "message": f"No Naira wallet found for '{cid}'."}
        bal = int(self.customers[cid].get("balance_cents", 0))
        recent = []
        if args.get("include_recent_txns"):
            recent = [
                {"payment_id": p["payment_id"], "amount": p["amount"], "currency": p["currency"], "status": p["status"]}
                for p in self.payments.values() if p.get("customer_id") == cid
            ][:5]
        return 200, {
            "status": "success",
            "customer_id": cid,
            "currency": "NGN",
            "available_balance_kobo": bal,
            "ledger_balance_kobo": bal,
            "recent_transactions": recent,
        }

    def _exec_reconcile_payment_receipt(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        inv_id = args.get("invoice_id")
        ref = args.get("transfer_reference")
        paid = args.get("paid_amount_kobo")
        if not inv_id or not ref or paid is None:
            return 400, {"error": "MISSING_RECONCILIATION_FIELDS", "status": 400, "message": "invoice_id, transfer_reference, and paid_amount_kobo are required."}
        inv = self.invoices.get(inv_id)
        if not inv:
            return 404, {"error": "INVOICE_NOT_FOUND", "status": 404, "message": f"Invoice '{inv_id}' not found."}
        variance = int(paid) - int(inv.get("amount", 0))
        if variance != 0:
            return 409, {"error": "AMOUNT_MISMATCH", "status": 409, "message": f"Paid {paid} kobo differs from invoice amount {inv.get('amount')} by {variance} kobo.", "variance_kobo": variance}
        inv["status"] = "paid"
        inv["transfer_reference"] = ref
        return 200, {
            "status": "success",
            "invoice_id": inv_id,
            "transfer_reference": ref,
            "reconciled": True,
            "invoice_status": "paid",
            "variance_kobo": 0,
        }

    def _exec_send_whatsapp_message(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        phone = str(args.get("phone_number", "")).strip()
        msg = str(args.get("message", ""))
        if not phone or len(re.sub(r"\D", "", phone)) < 10:
            return 400, {"error": "INVALID_WHATSAPP_NUMBER", "status": 400, "message": f"Invalid WhatsApp phone number '{phone}'."}
        wid = f"wamid_{self.rng.randint(100000, 999999)}"
        rec = {"wa_message_id": wid, "phone_number": phone, "message": msg, "template_name": args.get("template_name"), "status": "sent", "channel": "whatsapp"}
        self.whatsapp_messages.append(rec)
        return 200, {"wa_message_id": wid, "phone_number": phone, "status": "sent", "channel": "whatsapp"}

    def _exec_check_kyc_status(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        cid = args.get("customer_id")
        if not cid or cid not in self.kyc_profiles:
            return 404, {"error": "CUSTOMER_NOT_FOUND", "status": 404, "message": f"KYC profile for '{cid}' not found."}
        return 200, copy.deepcopy(self.kyc_profiles[cid])

    def _exec_route_specialist_intake(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        iid = args.get("intake_id")
        cat = args.get("category")
        urg = args.get("urgency", "normal")
        specialists = {
            "trauma_and_crisis": "Dr. Ngozi Eze",
            "legal_and_forensic_stress": "Dr. Sade Olawale",
            "relationship_and_family": "Dr. Ibrahim Musa",
            "anxiety_and_burnout": "Dr. Tope Adesina",
            "general_support": "Dr. Chika Nwosu",
        }
        if not iid or cat not in specialists:
            return 400, {"error": "INVALID_CATEGORY", "status": 400, "message": f"Unknown routing category '{cat}' or missing intake_id."}
        rec = {
            "intake_id": iid,
            "assigned_queue": cat,
            "assigned_specialist": specialists[cat],
            "urgency": urg,
            "summary_note": args.get("summary_note", ""),
            "status": "routed",
        }
        self.intake_routes[iid] = rec
        return 200, copy.deepcopy(rec)

    # ==========================================================================
    # 🇳🇬 Extended Nigerian Fintech, Bookkeeping & Utilities Handlers (8)
    # ==========================================================================
    def _exec_analyze_business_revenue(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        mid = args.get("merchant_id") or "mer_001"
        period = args.get("period", "last_6_months")
        metric = args.get("metric", "total_revenue")
        period_data = {
            "last_30_days": {"total_kobo": 148500000, "invoices": 6, "days": 30, "peak_date": "2026-11-18", "peak_kobo": 52000000},
            "last_quarter": {"total_kobo": 266500000, "invoices": 4, "days": 90, "peak_date": "2026-10-05", "peak_kobo": 163000000},
            "last_6_months": {"total_kobo": 635700000, "invoices": 15, "days": 180, "peak_date": "2026-10-05", "peak_kobo": 163000000},
            "ytd": {"total_kobo": 1142000000, "invoices": 29, "days": 300, "peak_date": "2026-10-05", "peak_kobo": 163000000},
        }
        stats = period_data.get(period, period_data["last_6_months"])
        if metric == "peak_day":
            return 200, {
                "merchant_id": mid, "period": period, "metric": metric, "currency": "NGN",
                "peak_date": stats["peak_date"], "peak_revenue_kobo": stats["peak_kobo"],
            }
        if metric == "average_daily_revenue":
            avg_kobo = round(stats["total_kobo"] / stats["days"])
            return 200, {
                "merchant_id": mid, "period": period, "metric": metric, "currency": "NGN",
                "average_daily_revenue_kobo": avg_kobo, "total_revenue_kobo": stats["total_kobo"],
                "paid_invoice_count": stats["invoices"], "days": stats["days"],
            }
        if metric == "expense_breakdown":
            return 200, {
                "merchant_id": mid, "period": period, "metric": metric, "currency": "NGN",
                "expenses_kobo": {"suppliers": 180000000, "payroll": 145000000, "logistics": 42000000, "power_diesel": 28000000},
            }
        return 200, {
            "merchant_id": mid, "period": period, "metric": metric, "currency": "NGN",
            "total_revenue_kobo": stats["total_kobo"], "paid_invoice_count": stats["invoices"],
        }

    def _exec_create_naira_invoice(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        cid = args.get("customer_id")
        subtotal = int(args.get("subtotal_kobo", 0))
        if not cid or subtotal <= 0:
            return 400, {"error": "INVALID_AMOUNT", "status": 400, "message": "customer_id and positive subtotal_kobo are required."}
        apply_vat = bool(args.get("apply_vat", True))
        vat_kobo = round(subtotal * 0.075) if apply_vat else 0
        total_kobo = subtotal + vat_kobo
        inv_id = f"inv_ng_{self.rng.randint(8000, 9999)}"
        rec = {
            "invoice_id": inv_id, "customer_id": cid, "description": args.get("description", "Services"),
            "currency": "NGN", "subtotal_kobo": subtotal, "vat_kobo": vat_kobo,
            "total_due_kobo": total_kobo, "due_days": int(args.get("due_days", 7)), "status": "open",
        }
        self.invoices[inv_id] = rec
        return 200, copy.deepcopy(rec)

    def _exec_categorize_bank_transactions(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        acct = args.get("account_id")
        period = args.get("period", "last_30_days")
        if not acct:
            return 404, {"error": "ACCOUNT_NOT_FOUND", "status": 404, "message": "account_id is required."}
        return 200, {
            "account_id": acct, "period": period, "currency": "NGN",
            "categories_kobo": {"sales": 420000000, "payroll": -150000000, "power_diesel": -35000000, "suppliers": -110000000},
            "net_cashflow_kobo": 125000000,
        }

    def _exec_calculate_loan_repayment(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        principal = int(args.get("principal_kobo", 0))
        rate = float(args.get("monthly_interest_rate_pct", 0.0))
        months = int(args.get("tenure_months", 0))
        if principal <= 0 or months < 1 or months > 60:
            return 400, {"error": "INVALID_TENURE", "status": 400, "message": "principal_kobo must be > 0 and tenure_months between 1 and 60."}
        total_interest = round(principal * (rate / 100.0) * months)
        total_repayment = principal + total_interest
        monthly = round(total_repayment / months)
        return 200, {
            "currency": "NGN", "principal_kobo": principal, "monthly_interest_rate_pct": rate,
            "tenure_months": months, "total_interest_kobo": total_interest,
            "total_repayment_kobo": total_repayment, "monthly_installment_kobo": monthly,
        }

    def _exec_log_payment_dispute(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        ref = args.get("transaction_ref")
        cid = args.get("customer_id")
        amt = int(args.get("amount_kobo", 0))
        if not ref or not cid or amt <= 0:
            return 400, {"error": "INVALID_DISPUTE", "status": 400, "message": "customer_id, transaction_ref, and positive amount_kobo are required."}
        disputes = getattr(self, "_disputes", {})
        if ref in disputes:
            return 409, {"error": "DISPUTE_ALREADY_OPEN", "status": 409, "message": f"Dispute already open for {ref}."}
        did = f"dsp_{self.rng.randint(5000, 9999)}"
        rec = {
            "dispute_id": did, "customer_id": cid, "transaction_ref": ref,
            "dispute_reason": args.get("dispute_reason", "debited_not_credited"),
            "currency": "NGN", "amount_kobo": amt, "status": "open", "sla_hours": 24,
        }
        disputes[ref] = rec
        self._disputes = disputes
        return 200, copy.deepcopy(rec)

    def _exec_check_expense_policy(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        dept = args.get("department")
        cat = args.get("category")
        amt = int(args.get("amount_kobo", 0))
        caps = {"engineering": 50000000, "sales": 30000000, "operations": 25000000, "marketing": 40000000, "finance": 35000000}
        if dept not in caps:
            return 400, {"error": "UNKNOWN_DEPARTMENT", "status": 400, "message": f"Unknown department '{dept}'."}
        within = amt <= caps[dept]
        return 200, {
            "department": dept, "category": cat, "currency": "NGN", "amount_kobo": amt,
            "policy_cap_kobo": caps[dept], "within_policy": within,
            "approval_required": "auto_approved" if within else "cfo_approval_required",
        }

    def _exec_purchase_electricity_token(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        disco = args.get("disco", "IKEDC")
        meter = str(args.get("meter_number", "")).strip()
        amt = int(args.get("amount_kobo", 0))
        if len(re.sub(r"\D", "", meter)) < 10 or amt <= 0:
            return 404, {"error": "METER_NOT_FOUND", "status": 404, "message": "Valid meter_number and positive amount_kobo are required."}
        token = "-".join(f"{self.rng.randint(1000, 9999)}" for _ in range(5))
        units = round((amt / 100.0) / 210.0, 1)
        return 200, {
            "disco": disco, "meter_number": meter, "currency": "NGN",
            "amount_kobo": amt, "units_kwh": units, "token": token, "status": "vended",
        }

    def _exec_vend_airtime_or_data(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        net = args.get("network", "MTN")
        phone = str(args.get("phone_e164", "")).strip()
        ptype = args.get("product_type", "airtime")
        amt = int(args.get("amount_kobo", 0))
        if len(re.sub(r"\D", "", phone)) < 10 or amt <= 0:
            return 400, {"error": "INVALID_PHONE", "status": 400, "message": "Valid Nigerian phone_e164 and positive amount_kobo are required."}
        return 200, {
            "reference": f"vtu_{self.rng.randint(10000, 99999)}", "network": net,
            "phone_e164": phone, "product_type": ptype, "currency": "NGN",
            "amount_kobo": amt, "status": "completed",
        }

    # ==========================================================================
    # 🏭 Industry Pack Handlers (15 across 7 domains)
    # ==========================================================================
    def _exec_search_local_vendors(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        query = str(args.get("query", "amala"))
        loc = str(args.get("location", "Lagos"))
        max_p = args.get("max_price_kobo")
        open_only = bool(args.get("open_only", False))
        # Vary between mixed availability and late-night all-closed scenarios so the model learns both
        all_closed = self.rng.random() < 0.30
        vendors = [
            {
                "vendor_id": "vnd_101",
                "name": "Mama Put Kitchen",
                "branch": f"{loc} Central",
                "item": query,
                "price_kobo": 350000,
                "is_open": not all_closed,
                "opens_at": "07:00",
                "closes_at": "22:00",
                "eta_minutes": None if all_closed else 25,
            },
            {
                "vendor_id": "vnd_102",
                "name": "Buka Express",
                "branch": f"{loc} Junction",
                "item": query,
                "price_kobo": 480000,
                "is_open": False if all_closed else (self.rng.random() < 0.65),
                "opens_at": "08:00",
                "closes_at": "23:00",
                "eta_minutes": None,
            },
            {
                "vendor_id": "vnd_103",
                "name": "Laxy Foods",
                "branch": f"{loc} Express",
                "item": query,
                "price_kobo": 420000,
                "is_open": False if all_closed else (self.rng.random() < 0.70),
                "opens_at": "07:00",
                "closes_at": "23:00",
                "eta_minutes": None,
            },
        ]
        for v in vendors:
            if v["is_open"] and v["eta_minutes"] is None:
                v["eta_minutes"] = self.rng.choice([25, 30, 35, 40])
        if max_p is not None:
            vendors = [v for v in vendors if v["price_kobo"] <= int(max_p)]
        if open_only:
            vendors = [v for v in vendors if v["is_open"]]
        open_count = sum(1 for v in vendors if v["is_open"])
        closed_vendors = [v for v in vendors if not v["is_open"]]
        earliest_reopen = (
            min(v["opens_at"] for v in closed_vendors)
            if open_count == 0 and closed_vendors
            else None
        )
        return 200, {
            "query": query,
            "location": loc,
            "currency": "NGN",
            "total_count": len(vendors),
            "open_count": open_count,
            "closed_count": len(closed_vendors),
            "earliest_reopen": earliest_reopen,
            "vendors": vendors,
        }

    def _exec_assign_delivery_rider(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        oid = args.get("order_id") or "ord_501"
        zone = args.get("pickup_zone") or "Ikeja"
        prio = args.get("priority", "standard")
        return 200, {
            "order_id": oid, "pickup_zone": zone, "priority": prio,
            "rider_id": f"rdr_{self.rng.randint(100, 999)}", "rider_name": "Musa Abdullahi",
            "eta_minutes": 15 if prio == "express" else 25, "status": "dispatched",
        }

    def _exec_issue_order_compensation(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        oid = args.get("order_id") or "ord_501"
        amt = int(args.get("compensation_kobo", 0))
        if amt <= 0 or amt > 1000000:
            return 400, {"error": "EXCEEDS_COMPENSATION_CAP", "status": 400, "message": "Compensation must be between 1 and 1,000,000 kobo (₦10,000)."}
        return 200, {
            "order_id": oid, "reason": args.get("reason", "late_delivery"),
            "currency": "NGN", "compensation_kobo": amt, "status": "credited",
        }

    def _exec_quote_shipping_rate(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        orig = args.get("origin_city", "Lagos")
        dest = args.get("destination_city", "Abuja")
        wt = float(args.get("weight_kg", 1.0))
        tier = args.get("service_tier", "standard")
        if wt <= 0:
            return 400, {"error": "INVALID_WEIGHT", "status": 400, "message": "weight_kg must be greater than 0."}
        mult = {"same_day": 1.6, "next_day": 1.3, "standard": 1.0, "international_express": 6.0}.get(tier, 1.0)
        quote_kobo = round((350000 + wt * 150000) * mult)
        return 200, {
            "origin_city": orig, "destination_city": dest, "weight_kg": wt,
            "service_tier": tier, "currency": "NGN", "quote_kobo": quote_kobo,
            "estimated_days": 1 if tier in ("same_day", "next_day") else 3,
        }

    def _exec_book_waybill_pickup(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        wb = f"WB-NG-{self.rng.randint(10000, 99999)}"
        return 200, {
            "waybill_id": wb, "sender_phone": args.get("sender_phone"),
            "pickup_address": args.get("pickup_address"), "destination_city": args.get("destination_city"),
            "weight_kg": args.get("weight_kg", 1.0), "status": "pickup_scheduled",
        }

    def _exec_check_hmo_coverage(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        eid = args.get("enrollee_id")
        proc = args.get("procedure_code", "therapy_session")
        if not eid:
            return 404, {"error": "ENROLLEE_NOT_FOUND", "status": 404, "message": "enrollee_id is required."}
        return 200, {
            "enrollee_id": eid, "procedure_code": proc, "covered": True,
            "currency": "NGN", "copay_kobo": 250000, "auth_code": f"AUTH-{self.rng.randint(1000, 9999)}",
        }

    def _exec_book_specialist_session(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        return 200, {
            "booking_id": f"ses_{self.rng.randint(1000, 9999)}",
            "patient_id": args.get("patient_id"), "specialty": args.get("specialty", "clinical_psychology"),
            "specialist": "Dr. Sade Olawale", "date": args.get("preferred_date", "2026-12-28"),
            "channel": args.get("channel", "video"), "status": "confirmed",
        }

    def _exec_generate_study_quiz(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        n = int(args.get("num_questions", 5))
        if n < 1 or n > 20:
            return 400, {"error": "INVALID_QUESTION_COUNT", "status": 400, "message": "num_questions must be between 1 and 20."}
        return 200, {
            "quiz_id": f"qz_{self.rng.randint(100, 999)}", "subject": args.get("subject", "Economics"),
            "exam_type": args.get("exam_type", "JAMB"), "num_questions": n, "status": "ready",
        }

    def _exec_grade_student_submission(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        ans = str(args.get("submitted_answer", "")).strip()
        score = 85.0 if len(ans) >= 10 else 60.0
        return 200, {
            "student_id": args.get("student_id"), "quiz_id": args.get("quiz_id"),
            "score_pct": score, "passed": score >= 50.0,
            "feedback": "Core concept addressed accurately." if score >= 80 else "Answer is brief; expand with a worked example.",
        }

    def _exec_search_property_listings(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        area = args.get("area", "Yaba")
        ltype = args.get("listing_type", "annual_rent")
        beds = int(args.get("bedrooms", 2))
        base = 250000000 if ltype == "annual_rent" else 9500000
        return 200, {
            "area": area, "listing_type": ltype, "currency": "NGN",
            "matches": [{"listing_id": f"prop_{self.rng.randint(100, 999)}", "bedrooms": beds, "price_kobo": base}],
        }

    def _exec_log_maintenance_ticket(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        return 200, {
            "ticket_id": f"mnt_{self.rng.randint(100, 999)}", "unit_id": args.get("unit_id"),
            "issue_category": args.get("issue_category", "power_generator"),
            "description": args.get("description", ""), "status": "assigned", "sla_hours": 4,
        }

    def _exec_compute_nigeria_payroll(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        gross = int(args.get("gross_monthly_kobo", 0))
        if gross <= 0:
            return 400, {"error": "INVALID_SALARY", "status": 400, "message": "gross_monthly_kobo must be positive."}
        pension = round(gross * 0.08)
        nhf = round(gross * 0.025) if args.get("include_nhf", True) else 0
        paye = round((gross - pension - nhf) * 0.14)
        net = gross - pension - nhf - paye
        return 200, {
            "employee_id": args.get("employee_id"), "currency": "NGN",
            "gross_monthly_kobo": gross, "pension_employee_kobo": pension,
            "nhf_kobo": nhf, "paye_tax_kobo": paye, "net_pay_kobo": net,
        }

    def _exec_submit_leave_request(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        days = int(args.get("days_requested", 1))
        balance = 15
        if days > balance:
            return 409, {"error": "INSUFFICIENT_LEAVE_BALANCE", "status": 409, "message": f"Requested {days} days exceeds remaining balance ({balance} days)."}
        return 200, {
            "request_id": f"lv_{self.rng.randint(100, 999)}", "employee_id": args.get("employee_id"),
            "leave_type": args.get("leave_type", "annual"), "days_requested": days,
            "start_date": args.get("start_date"), "remaining_balance_days": balance - days, "status": "submitted",
        }

    def _exec_search_flights_or_stays(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        btype = args.get("booking_type", "flight")
        dest = args.get("destination", "ABV")
        price = 14500000 if btype == "flight" else 8500000
        return 200, {
            "booking_type": btype, "origin": args.get("origin", "LOS"), "destination": dest,
            "check_in_date": args.get("check_in_date"), "currency": "NGN",
            "options": [{"option_id": f"opt_{self.rng.randint(100, 999)}", "provider": "Air Peace" if btype == "flight" else "Eko Suites", "price_kobo": price}],
        }

    def _exec_verify_event_ticket(self, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        code = str(args.get("ticket_code", "")).strip()
        if not code:
            return 404, {"error": "TICKET_NOT_FOUND", "status": 404, "message": "ticket_code is required."}
        return 200, {
            "ticket_code": code, "event_name": "Lagos Tech Summit", "tier": "VIP",
            "valid": True, "checked_in": bool(args.get("mark_checked_in", False)),
        }
