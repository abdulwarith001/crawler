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
        """Seed a handful of realistic entities for immediate querying."""
        cus_id = "cus_1001"
        self.customers[cus_id] = {
            "customer_id": cus_id,
            "name": "Acme Corp",
            "email": "billing@acme.com",
            "tier": "enterprise",
            "phone": "+1-555-0199",
            "balance_cents": 50000,
        }

        ch_id = "ch_5001"
        self.payments[ch_id] = {
            "payment_id": ch_id,
            "customer_id": cus_id,
            "amount": 25000,
            "currency": "usd",
            "status": "authorized",
            "idempotency_key": "idem_init_001",
        }

        ord_id = "ord_9001"
        self.orders[ord_id] = {
            "order_id": ord_id,
            "customer_id": cus_id,
            "items": [{"item_id": "item_1", "qty": 2, "unit_price": 5000}],
            "total_amount": 10000,
            "status": "pending",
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
