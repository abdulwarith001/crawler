"""
Deterministic Scenario Engine & Pre-Generation Structural Reservation.

Establishes hidden ground truth, invariants, and entity values BEFORE the LLM
is invoked. Partitions tools and transitions into Train vs Held-Out Eval up front.
"""

from dataclasses import dataclass, field
import random
from typing import Any, Dict, List, Optional, Set, Tuple

from llm.tools.contract import CallPolicy, RecoveryAction, SimulatedError, ToolContract
from llm.tools.generator.config import StructuralSplitsConfig, SyntheticToolConfig
from llm.tools.generator.state import HiddenGroundTruth
from llm.tools.library import ALL_TOOLS, DOMAIN_TOOLS, TOOL_REGISTRY


# Hard negative prompts (Zero tool calling discipline)
HARD_NEGATIVE_BANK = [
    # Payments Domain
    ("payments",
     "What is the difference between an API idempotency key and a cryptographic nonce in financial transaction processing?",
     "An idempotency key guarantees that executing the same payment request multiple times yields the exact same state without duplicate charges, whereas a nonce is a single-use random value used primarily in cryptographic handshakes to prevent replay attacks."),
    ("payments",
     "How does the 3D Secure 2.0 protocol reduce checkout friction compared to legacy 3DS1 while maintaining fraud liability shift?",
     "3DS2 transmits hundreds of contextual biometric and device data elements directly to the card issuer in the background, enabling frictionless risk assessment without redirecting the user unless high risk triggers a step-up challenge."),
    ("payments",
     "Why do enterprise financial ledger systems mandate immutable double-entry bookkeeping over direct database balance updates?",
     "Double-entry bookkeeping guarantees mathematical consistency by recording every transaction as matching debits and credits across two accounts, preventing balance drift and creating a tamper-evident audit trail."),
    ("payments",
     "What are the settlement and reversibility trade-offs between automated clearing house (ACH) transfers and real-time gross settlement (RTGS) wires?",
     "ACH transfers are batched, take 1 to 3 business days to settle, and can be clawed back for up to 60 days for unauthorized debits, whereas RTGS wire transfers settle immediately on a central bank ledger and are legally irrevocable once cleared."),

    # Database Domain
    ("database",
     "Our queries are slowing down on large tables. Can you explain how a B-Tree index improves SQL query performance compared to a full table scan?",
     "A B-Tree index organizes database keys into a balanced hierarchical tree structure, reducing the lookup complexity from an O(N) linear disk scan down to O(log N) tree traversals."),
    ("database",
     "How does multi-version concurrency control (MVCC) in PostgreSQL enable concurrent reads and writes without table locking?",
     "MVCC maintains multiple tuple snapshots tagged with transaction IDs (xmin/xmax), allowing readers to access consistent historic snapshots while concurrent writers create new versions without acquiring shared read locks."),
    ("database",
     "What causes replication lag in asynchronous PostgreSQL read replicas, and how can applications mitigate read-your-own-writes inconsistencies?",
     "Replication lag occurs when write-ahead logs (WAL) cannot be transferred or replayed on replicas as fast as primary write throughput; applications mitigate this by routing critical post-mutation reads directly to the primary or waiting on specific LSN positions."),
    ("database",
     "When should an engineering team choose optimistic locking over pessimistic locking in high-throughput transactional databases?",
     "Optimistic locking (using version columns) is ideal for low-contention environments where conflicts are rare, avoiding database lock overhead; pessimistic locking (SELECT FOR UPDATE) is necessary for high-contention rows like limited inventory."),

    # DevOps & Infrastructure Domain
    ("devops",
     "What is the industry best practice for handling eventual consistency and state synchronization in microservices architectures?",
     "In microservices, eventual consistency is best managed using asynchronous event-driven messaging (e.g. Kafka), the Saga pattern with compensating transactions, and idempotent consumers."),
    ("devops",
     "What is the operational difference between Kubernetes liveness probes and readiness probes during container lifecycle management?",
     "A liveness probe determines if a container has crashed or deadlocked, triggering a pod restart if it fails, whereas a readiness probe determines if the application can accept traffic, temporarily removing the pod from service endpoints without restarting it."),
    ("devops",
     "How does the token bucket algorithm compare to the sliding window counter algorithm for distributed API rate limiting?",
     "Token bucket permits burst traffic up to bucket capacity while refilling at a constant rate, whereas sliding window counters provide smoother boundary enforcement across moving time windows, preventing burst attacks at window boundaries."),
    ("devops",
     "Why are distributed tracing frameworks adopting the W3C TraceContext standard across heterogeneous service meshes?",
     "W3C TraceContext standardizes the `traceparent` and `tracestate` HTTP headers across vendor platforms, ensuring end-to-end request tracing is preserved across third-party gateways, proxies, and multi-cloud boundaries."),

    # Storage Domain
    ("storage",
     "How do pre-signed URLs provide secure temporary download access to cloud object storage without exposing private credentials?",
     "A pre-signed URL embeds a cryptographic signature generated using the storage account's private secret key, authorizing access only to a specific object and expiring after a configured TTL."),
    ("storage",
     "What is the difference between client-side checksum verification (e.g. SHA-256) and storage provider ETag verification in multi-part uploads?",
     "Client-side SHA-256 verifies end-to-end cryptographic payload integrity from the source disk, whereas S3 multi-part ETags are typically MD5 hashes of individual part checksums concatenated and cannot verify the single overall file checksum alone."),
    ("storage",
     "How do Object Lock and Write-Once-Read-Many (WORM) storage policies enforce compliance in financial record archives?",
     "WORM storage policies block object deletion and overwriting even by root or administrator credentials until a designated legal retention period expires, satisfying SEC Rule 17a-4 and FINRA compliance requirements."),

    # Web & Security Domain
    ("web",
     "How does TLS certificate chain verification work under the hood during an HTTPS handshake?",
     "TLS verification operates by having the client validate the server's leaf certificate against intermediate certificates and a local root Certificate Authority (CA) trust store, checking signatures, valid validity dates, and hostnames."),
    ("web",
     "Why is Proof Key for Code Exchange (PKCE) now required for OAuth 2.1 public clients, and how does it prevent authorization code injection?",
     "PKCE generates a one-time cryptographic code verifier and code challenge, ensuring that even if an interceptor intercepts the authorization code on a mobile or SPA redirect URI, they cannot exchange it for tokens without the client's secret verifier."),
    ("web",
     "What triggers a Cross-Origin Resource Sharing (CORS) preflight OPTIONS request in modern web browsers?",
     "A CORS preflight OPTIONS request is triggered whenever a cross-origin request uses methods other than GET/HEAD/POST, contains custom headers, or uses a Content-Type other than text/plain, multipart/form-data, or application/x-www-form-urlencoded."),

    # CRM & Identity Domain
    ("crm",
     "What is the fundamental difference between role-based access control (RBAC) and attribute-based access control (ABAC) in customer identity management?",
     "RBAC assigns permissions strictly based on predefined static user roles (e.g., admin, viewer), whereas ABAC dynamically evaluates rich contextual attributes (e.g., user department, resource sensitivity, IP address, and time of day) using policy evaluation engines."),
    ("crm",
     "How do enterprise CRMs comply with GDPR 'Right to be Forgotten' when customer identifiers exist in append-only event streams?",
     "CRMs implement cryptographic erasure (crypto-shredding), encrypting each customer's personally identifiable data with a unique per-customer key; when an erasure request is received, destroying the key renders all historical event payloads irrecoverable."),

    # Calendar & Communications Domain
    ("calendar",
     "How do calendar scheduling engines resolve timezone discrepancies during daylight saving time (DST) boundary shifts?",
     "Scheduling engines store events in UTC alongside the original IANA timezone identifier (e.g. 'America/New_York'), re-evaluating the local wall-clock offset against the Olson timezone database to preserve recurrence intervals across DST shifts."),
    ("communication",
     "What is the technical purpose of DKIM, SPF, and DMARC alignment in enterprise transactional email infrastructure?",
     "SPF verifies that the sending IP is authorized by the domain's DNS, DKIM cryptographically signs message headers to detect tampering, and DMARC requires SPF or DKIM to align with the visible 'From' header to prevent domain spoofing."),
]


class StructuralPartition:
    """
    Partitions the 50 ToolContracts into Training (Anneal + SFT) and
    Held-Out Evaluation pools prior to data generation.
    """

    def __init__(self, config: StructuralSplitsConfig):
        self.held_out_domains = set(config.held_out_domains)
        self.held_out_tool_names = set(config.held_out_tools)

        self.eval_tools: List[ToolContract] = []
        self.train_tools: List[ToolContract] = []

        for tool in ALL_TOOLS:
            is_held_out = (
                tool.domain in self.held_out_domains
                or tool.name in self.held_out_tool_names
            )
            if is_held_out:
                self.eval_tools.append(tool)
            else:
                self.train_tools.append(tool)

    def get_tool_pool(self, split: str) -> List[ToolContract]:
        """Return strictly isolated tool candidates for the requested split."""
        if split == "eval":
            return self.eval_tools if self.eval_tools else ALL_TOOLS
        return self.train_tools


@dataclass
class ScenarioSpec:
    """Complete specification of a scenario before linguistic realization."""
    scenario_id: str
    scenario_type: str
    split_target: str
    available_tools: List[ToolContract]
    hidden_ground_truth: HiddenGroundTruth
    intent_description: str
    seed_entities: Dict[str, Any]
    persona: str
    follow_up_intent: Optional[str] = None
    follow_up_entities: Optional[Dict[str, Any]] = None

    @property
    def hidden(self) -> HiddenGroundTruth:
        return self.hidden_ground_truth


class DeterministicScenarioEngine:
    """
    Generates ground-truth specifications for each trajectory.
    """

    PERSONAS = [
        "Senior DevOps On-Call Engineer",
        "E-Commerce Operations Merchant",
        "Enterprise Finance Billing Clerk",
        "Database Administrator",
        "Customer Support Specialist",
        "Lead Software Architect",
        "Security & Compliance Officer",
    ]

    def __init__(self, config: SyntheticToolConfig, seed: int = 42):
        self.config = config
        self.rng = random.Random(seed)
        self.partition = StructuralPartition(config.structural_splits)

    def generate_scenario_spec(
        self, split_target: str = "anneal", scenario_type: Optional[str] = None
    ) -> ScenarioSpec:
        """Create a deterministic ground-truth scenario specification."""
        if scenario_type is None:
            weights = self.config.scenarios.target_distribution
            types = list(weights.keys())
            probs = [weights[t] for t in types]
            scenario_type = self.rng.choices(types, weights=probs, k=1)[0]

        tool_pool = self.partition.get_tool_pool(split_target)
        persona = self.rng.choice(self.PERSONAS)
        scenario_id = f"{scenario_type[:4]}_{split_target[:3]}_{self.rng.randint(100000, 999999)}"

        if scenario_type == "single_call":
            return self._build_single_call(scenario_id, split_target, tool_pool, persona)
        elif scenario_type == "sequential_chain":
            return self._build_sequential_chain(scenario_id, split_target, tool_pool, persona)
        elif scenario_type == "parallel_calls":
            return self._build_parallel_calls(scenario_id, split_target, tool_pool, persona)
        elif scenario_type == "interactive_dialogue":
            return self._build_interactive_dialogue(scenario_id, split_target, tool_pool, persona)
        elif scenario_type == "failure_recovery":
            return self._build_failure_recovery(scenario_id, split_target, tool_pool, persona)
        elif scenario_type == "hard_negative":
            return self._build_hard_negative(scenario_id, split_target, tool_pool, persona)
        else:
            return self._build_clarification(scenario_id, split_target, tool_pool, persona)

    def _generate_entity_value(self, p_name: str, p_def: Dict[str, Any], prefix: str = "") -> Any:
        """Generate realistic, deterministic domain values with compact tokens."""
        if "enum" in p_def:
            return self.rng.choice(p_def["enum"])
        elif p_def.get("type") == "integer":
            return self.rng.choice([1000, 2500, 5000, 100])
        elif p_def.get("type") == "number":
            return round(self.rng.uniform(10.0, 500.0), 2)
        elif p_def.get("type") == "boolean":
            return self.rng.choice([True, False])
        elif p_def.get("type") == "array":
            if "skus" in p_name:
                return ["SKU_PROD_101", "SKU_PROD_102"]
            elif "items" in p_name:
                return [{"sku": "SKU_PROD_101", "quantity": 2, "unit_price": 2500}]
            elif "attendees" in p_name:
                return ["alex.smith@example.com", "billing-team@enterprise.internal"]
            elif "cc" in p_name:
                return ["ops-lead@enterprise.internal"]
            else:
                item_type = p_def.get("items", {}).get("type", "string")
                if item_type == "string":
                    return ["tag_audit_2026", "tag_p1_incident"]
                return []
        elif p_def.get("type") == "object":
            if "address" in p_name:
                return {"street": "100 Innovation Way", "city": "Nairobi", "postal_code": "00100", "country": "KE"}
            elif "updates" in p_name or "data" in p_name:
                return {"status": "active", "updated_at": "2026-09-05T02:00:00Z"}
            elif "items" in p_name:
                return [{"item_id": "item_101", "quantity": 2, "price_cents": 2500}]
            return {"status": "active", "source": "production_api"}
        elif p_name == "content_base64":
            return "data:application/pdf;base64,JVBERi0xLjQK..."
        elif p_name == "filename":
            return self.rng.choice(["inventory_export.csv", "annual_report.pdf", "customer_records.json", "access_log.txt"])
        elif p_name == "email":
            return f"user_{self.rng.randint(100, 999)}@example.com"
        elif p_name in ("phone", "phone_number"):
            return f"+1-555-{self.rng.randint(100, 999)}-{self.rng.randint(1000, 9999)}"
        elif p_name in ("name", "customer_name", "full_name"):
            return self.rng.choice(["Alex Smith", "Sarah Connor", "David Miller", "Elena Rostova", "Marcus Vance"])
        elif p_name in ("company", "organization"):
            return self.rng.choice(["Acme Corp", "Stripe Inc", "Globex Global", "Initech", "Soylent Corp"])
        elif p_name in ("location", "venue"):
            return self.rng.choice(["Conference Room B", "Building 4 - 2nd Floor", "Zoom Meeting Room 1", "HQ Executive Boardroom"])
        elif p_name in ("description", "statement_descriptor"):
            return self.rng.choice(["Monthly SaaS Subscription", "Enterprise Infrastructure Retainer", "API Usage Overage Charge"])
        elif p_name in ("extension", "file_extension"):
            return self.rng.choice(["csv", "json", "pdf", "txt", "parquet"])
        elif p_name in ("event_name", "event"):
            return self.rng.choice(["user_checkout_completed", "invoice_payment_failed", "api_rate_limit_exceeded"])
        elif p_name in ("new_start_time", "new_start"):
            return "2026-09-11T10:00:00Z"
        elif p_name in ("new_end_time", "new_end"):
            return "2026-09-11T11:00:00Z"
        elif p_name in ("reason", "cancellation_reason"):
            return self.rng.choice(["duplicate_billing", "customer_requested_cancellation", "order_adjusted"])
        elif p_name == "currency":
            return self.rng.choice(["usd", "eur", "gbp"])
        elif p_name == "coupon_code":
            return self.rng.choice(["SAVE15", "WELCOME20", "PROMO10", "FLASH50"])
        elif p_name == "url":
            return self.rng.choice([
                "https://docs.enterprise.internal/policies/billing-v1",
                "https://security.internal/guides/oauth2-pkce",
                "https://engineering.internal/articles/postgres-indexing",
                "https://ai.research.internal/papers/transformer-attention",
                "https://logistics.enterprise.internal/compliance/customs-freight",
            ])
        elif p_name in ("query", "search_term", "q"):
            return self.rng.choice([
                "failed webhook deliveries",
                "quarterly revenue breakdown",
                "pending invoice approvals",
                "high memory utilization alert",
                "active enterprise subscriptions",
                "unauthorized access attempts",
                "database connection pool exhaustion",
                "unshipped priority orders",
            ])
        elif p_name in ("table_name", "table"):
            return self.rng.choice([
                "customers",
                "orders",
                "billing_transactions",
                "audit_logs",
                "user_sessions",
                "inventory_items",
                "payment_intents",
                "invoices",
            ])
        elif p_name in ("service_name", "service"):
            return self.rng.choice([
                "auth-service",
                "payments-api",
                "checkout-worker",
                "notification-service",
                "ingestion-pipeline",
                "inventory-sync",
                "reporting-service",
            ])
        elif p_name in ("tracking_number", "tracking_code"):
            return self.rng.choice([
                "1Z999AA10123456784",
                "DHL-789012345",
                "FDX-98214051",
                "USPS-9400111899",
                "UPS-88421903",
            ])
        elif p_name in ("start_date", "start"):
            return self.rng.choice(["2026-09-01", "2026-09-05", "2026-09-10"])
        elif p_name in ("end_date", "end"):
            return self.rng.choice(["2026-09-15", "2026-09-20", "2026-09-30"])
        elif p_name in ("start_time", "starts_at"):
            return "2026-09-10T14:00:00Z"
        elif p_name in ("end_time", "ends_at"):
            return "2026-09-10T15:00:00Z"
        elif p_name in ("title", "summary"):
            return self.rng.choice([
                "Engineering Architecture Sync",
                "Q3 Financial Performance Review",
                "Sprint Planning Meeting",
                "Security Incident Retrospective",
                "Vendor Contract Review",
            ])
        elif p_name in ("subject", "headline"):
            return self.rng.choice([
                "Urgent: Payment Processing Exception",
                "Invoice #8892 Overdue Notice",
                "Scheduled Maintenance: Core Database",
                "API Key Expiration Warning",
                "Q3 Revenue Report Available",
            ])
        elif p_name in ("message", "body", "content", "text"):
            return self.rng.choice([
                "Please review and sign off on the attached compliance audit before EOD.",
                "The customer requested an update regarding their invoice status.",
                "Automated notification: Database failover completed successfully.",
                "Follow-up regarding the scheduled infrastructure migration this weekend.",
            ])
        elif p_name in ("recipient", "to", "email_to"):
            return self.rng.choice([
                "billing-team@enterprise.internal",
                "sarah.connor@acme.corp",
                "security-ops@platform.io",
                "finance-leads@company.org",
            ])
        elif p_name in ("folder", "directory", "path"):
            return self.rng.choice([
                "/documents/invoices",
                "/reports/2026",
                "/exports/backups",
                "/legal/contracts",
                "/audit_logs",
            ])
        elif p_name in ("metric_type", "metric"):
            return self.rng.choice(["cpu", "memory", "network_io", "disk_utilization"])
        elif "id" in p_name:
            tag = p_name[:3] if len(p_name) >= 3 else "ent"
            return f"{tag}_{self.rng.randint(10000, 99999)}"
        else:
            return f"std_{p_name}"

    def _build_single_call(
        self, scenario_id: str, split: str, tool_pool: List[ToolContract], persona: str
    ) -> ScenarioSpec:
        tool = self.rng.choice(tool_pool)
        available = [tool] + [t for t in self.rng.sample(tool_pool, min(4, len(tool_pool))) if t.name != tool.name]
        self.rng.shuffle(available)

        seed_entities: Dict[str, Any] = {}
        for p_name, p_def in tool.parameters.get("properties", {}).items():
            if p_name in tool.parameters.get("required", []):
                seed_entities[p_name] = self._generate_entity_value(p_name, p_def)

        hidden = HiddenGroundTruth(
            scenario_id=scenario_id,
            scenario_type="single_call",
            ground_truth_policy=CallPolicy.REQUIRED,
            expected_tools_ordered=[tool.name],
            expected_arguments={tool.name: seed_entities},
        )

        intent = f"User needs to execute '{tool.name}' with specific parameters: {seed_entities}."
        return ScenarioSpec(scenario_id, "single_call", split, available, hidden, intent, seed_entities, persona)

    def _build_sequential_chain(
        self, scenario_id: str, split: str, tool_pool: List[ToolContract], persona: str
    ) -> ScenarioSpec:
        tools_with_succ = [t for t in tool_pool if t.compatible_successors]
        tool_a = self.rng.choice(tools_with_succ) if tools_with_succ else tool_pool[0]
        succ_name = self.rng.choice(tool_a.compatible_successors) if tool_a.compatible_successors else tool_pool[1].name
        tool_b = TOOL_REGISTRY.get(succ_name, tool_pool[1])

        avail_dict = {t.name: t for t in [tool_a, tool_b] + self.rng.sample(tool_pool, min(3, len(tool_pool)))}
        available = list(avail_dict.values())
        self.rng.shuffle(available)

        seed_entities: Dict[str, Any] = {}
        for p_name, p_def in tool_a.parameters.get("properties", {}).items():
            if p_name in tool_a.parameters.get("required", []):
                seed_entities[p_name] = self._generate_entity_value(p_name, p_def)

        hidden = HiddenGroundTruth(
            scenario_id=scenario_id,
            scenario_type="sequential_chain",
            ground_truth_policy=CallPolicy.REQUIRED,
            expected_tools_ordered=[tool_a.name, tool_b.name],
            expected_arguments={tool_a.name: seed_entities},
        )

        intent = f"User needs to first perform '{tool_a.name}' with {seed_entities}, and then feed its output to execute '{tool_b.name}'."
        return ScenarioSpec(scenario_id, "sequential_chain", split, available, hidden, intent, seed_entities, persona)

    def _build_parallel_calls(
        self, scenario_id: str, split: str, tool_pool: List[ToolContract], persona: str
    ) -> ScenarioSpec:
        tool1, tool2 = self.rng.sample(tool_pool, 2)
        avail_dict = {t.name: t for t in [tool1, tool2] + self.rng.sample(tool_pool, min(3, len(tool_pool)))}
        available = list(avail_dict.values())
        self.rng.shuffle(available)

        args1 = {}
        for p_name, p_def in tool1.parameters.get("properties", {}).items():
            if p_name in tool1.parameters.get("required", []):
                args1[p_name] = self._generate_entity_value(p_name, p_def)

        args2 = {}
        for p_name, p_def in tool2.parameters.get("properties", {}).items():
            if p_name in tool2.parameters.get("required", []):
                args2[p_name] = self._generate_entity_value(p_name, p_def)

        seed_entities = {**args1, **args2}

        hidden = HiddenGroundTruth(
            scenario_id=scenario_id,
            scenario_type="parallel_calls",
            ground_truth_policy=CallPolicy.REQUIRED,
            expected_tools_ordered=[tool1.name, tool2.name],
            expected_arguments={tool1.name: args1, tool2.name: args2},
        )

        intent = f"Simultaneously execute two independent operations: {tool1.name} with {args1}, and {tool2.name} with {args2}."
        return ScenarioSpec(scenario_id, "parallel_calls", split, available, hidden, intent, seed_entities, persona)

    def _build_failure_recovery(
        self, scenario_id: str, split: str, tool_pool: List[ToolContract], persona: str
    ) -> ScenarioSpec:
        tools_with_err = [t for t in tool_pool if t.simulated_errors]
        tool = self.rng.choice(tools_with_err) if tools_with_err else tool_pool[0]
        sim_error = self.rng.choice(tool.simulated_errors) if tool.simulated_errors else SimulatedError(
            error_code="RESOURCE_NOT_FOUND", status_code=404, message="Target resource not found.", expected_recovery=RecoveryAction.ASK_USER
        )

        available = [tool]
        # Only guarantee fallback tool availability when an authentic recovery edge exists
        if getattr(tool, "recovery_edge", None):
            fb_tool_name = tool.recovery_edge.fallback_tool
            fb_tool_obj = next((t for t in tool_pool if t.name == fb_tool_name), None) or TOOL_REGISTRY.get(fb_tool_name)
            if fb_tool_obj and fb_tool_obj not in available:
                available.append(fb_tool_obj)
        
        remaining = [t for t in tool_pool if t not in available]
        available += self.rng.sample(remaining, min(max(0, 5 - len(available)), len(remaining)))
        self.rng.shuffle(available)

        seed_entities = {}
        for p_name, p_def in tool.parameters.get("properties", {}).items():
            if p_name in tool.parameters.get("required", []):
                seed_entities[p_name] = self._generate_entity_value(p_name, p_def)

        if getattr(tool, "recovery_edge", None) and tool.recovery_edge:
            for fb_k, fb_v in tool.recovery_edge.fallback_args.items():
                if fb_k not in seed_entities:
                    seed_entities[fb_k] = fb_v

        hidden = HiddenGroundTruth(
            scenario_id=scenario_id,
            scenario_type="failure_recovery",
            ground_truth_policy=CallPolicy.REQUIRED,
            expected_tools_ordered=[tool.name],
            expected_arguments={tool.name: seed_entities},
            injected_error=sim_error,
            expected_recovery=sim_error.expected_recovery,
        )

        intent = f"User asks to run '{tool.name}' with {seed_entities}. The tool will fail with status {sim_error.status_code} ({sim_error.error_code}), and the assistant must handle the failure gracefully."
        return ScenarioSpec(scenario_id, "failure_recovery", split, available, hidden, intent, seed_entities, persona)

    def _build_hard_negative(
        self, scenario_id: str, split: str, tool_pool: List[ToolContract], persona: str
    ) -> ScenarioSpec:
        target_domain, question, answer = self.rng.choice(HARD_NEGATIVE_BANK)
        domain_tools = [t for t in tool_pool if t.domain == target_domain]
        other_tools = [t for t in tool_pool if t.domain != target_domain]
        chosen = (domain_tools[:3] if domain_tools else []) + (other_tools[:2] if other_tools else [])
        if len(chosen) < 5:
            chosen += self.rng.sample(tool_pool, min(5 - len(chosen), len(tool_pool)))
        available = chosen[:5]
        self.rng.shuffle(available)

        hidden = HiddenGroundTruth(
            scenario_id=scenario_id,
            scenario_type="hard_negative",
            ground_truth_policy=CallPolicy.FORBIDDEN,
            expected_tools_ordered=[],
        )

        seed_entities = {"conceptual_question": question, "reference_answer": answer}
        intent = f"User asks a conceptual technical question: '{question}'. Tools are declared, but calling any tool is strictly FORBIDDEN."
        return ScenarioSpec(scenario_id, "hard_negative", split, available, hidden, intent, seed_entities, persona)

    def _build_clarification(
        self, scenario_id: str, split: str, tool_pool: List[ToolContract], persona: str
    ) -> ScenarioSpec:
        tools_with_req = [t for t in tool_pool if t.parameters.get("required")]
        tool = self.rng.choice(tools_with_req) if tools_with_req else tool_pool[0]
        missing_param = tool.parameters.get("required", ["id"])[0]

        available = [tool] + [t for t in self.rng.sample(tool_pool, min(4, len(tool_pool))) if t.name != tool.name]
        seed_entities = {"tool_name": tool.name, "missing_parameter": missing_param}

        hidden = HiddenGroundTruth(
            scenario_id=scenario_id,
            scenario_type="clarification",
            ground_truth_policy=CallPolicy.CLARIFY,
            expected_tools_ordered=[],
            missing_param=missing_param,
        )

        intent = f"User expresses intent to use '{tool.name}' but omits mandatory parameter '{missing_param}'. Assistant must ask a clarifying question."
        return ScenarioSpec(scenario_id, "clarification", split, available, hidden, intent, seed_entities, persona)

    def _build_interactive_dialogue(
        self, scenario_id: str, split: str, tool_pool: List[ToolContract], persona: str
    ) -> ScenarioSpec:
        """
        Multi-Turn Human-Agent Dialogue:
        Pattern 1 (Clarification Resolution): User asks with missing parameter -> Assistant asks clarification -> User provides parameter in Turn 2 -> Assistant executes tool -> Success.
        Pattern 2 (Conversational Goal Chaining): User asks Step 1 -> Assistant executes Tool A -> User follow-up asks Step 2 -> Assistant executes Tool B -> Final synthesis.
        """
        pattern = self.rng.choice(["clarification_resolution", "goal_chaining"])

        if pattern == "goal_chaining":
            tools_with_succ = [t for t in tool_pool if t.compatible_successors]
            tool_a = self.rng.choice(tools_with_succ) if tools_with_succ else tool_pool[0]
            succ_name = self.rng.choice(tool_a.compatible_successors) if tool_a.compatible_successors else tool_pool[1].name
            tool_b = TOOL_REGISTRY.get(succ_name, tool_pool[1])

            avail_dict = {t.name: t for t in [tool_a, tool_b] + self.rng.sample(tool_pool, min(3, len(tool_pool)))}
            available = list(avail_dict.values())
            self.rng.shuffle(available)

            args_a: Dict[str, Any] = {}
            for p_name, p_def in tool_a.parameters.get("properties", {}).items():
                if p_name in tool_a.parameters.get("required", []):
                    args_a[p_name] = self._generate_entity_value(p_name, p_def)

            hidden = HiddenGroundTruth(
                scenario_id=scenario_id,
                scenario_type="interactive_dialogue",
                ground_truth_policy=CallPolicy.REQUIRED,
                expected_tools_ordered=[tool_a.name, tool_b.name],
                expected_arguments={tool_a.name: args_a},
            )

            intent = f"User asks to inspect or query using '{tool_a.name}' with {args_a}."
            follow_up_intent = f"After reviewing the initial result from '{tool_a.name}', user asks to perform follow-up action '{tool_b.name}'."

            return ScenarioSpec(
                scenario_id=scenario_id,
                scenario_type="interactive_dialogue",
                split_target=split,
                available_tools=available,
                hidden_ground_truth=hidden,
                intent_description=intent,
                seed_entities=args_a,
                persona=persona,
                follow_up_intent=follow_up_intent,
                follow_up_entities={"pattern": "goal_chaining", "tool_b": tool_b.name},
            )

        else:
            # clarification_resolution
            tools_with_req = [t for t in tool_pool if t.parameters.get("required") and len(t.parameters["required"]) >= 1]
            tool = self.rng.choice(tools_with_req) if tools_with_req else tool_pool[0]
            req_params = tool.parameters.get("required", ["id"])
            missing_param = self.rng.choice(req_params)

            full_args: Dict[str, Any] = {}
            for p_name, p_def in tool.parameters.get("properties", {}).items():
                if p_name in req_params:
                    full_args[p_name] = self._generate_entity_value(p_name, p_def)

            initial_entities = {k: v for k, v in full_args.items() if k != missing_param}
            follow_up_entities = {missing_param: full_args[missing_param]}

            available = [tool] + [t for t in self.rng.sample(tool_pool, min(4, len(tool_pool))) if t.name != tool.name]
            self.rng.shuffle(available)

            hidden = HiddenGroundTruth(
                scenario_id=scenario_id,
                scenario_type="interactive_dialogue",
                ground_truth_policy=CallPolicy.REQUIRED,
                expected_tools_ordered=[tool.name],
                expected_arguments={tool.name: full_args},
                missing_param=missing_param,
            )

            intent = f"User asks to run '{tool.name}' with {initial_entities}, but omits required parameter '{missing_param}'. Assistant will ask for '{missing_param}'."
            follow_up_intent = f"User provides the requested '{missing_param}'={full_args[missing_param]} so assistant can execute '{tool.name}'."

            return ScenarioSpec(
                scenario_id=scenario_id,
                scenario_type="interactive_dialogue",
                split_target=split,
                available_tools=available,
                hidden_ground_truth=hidden,
                intent_description=intent,
                seed_entities=initial_entities,
                persona=persona,
                follow_up_intent=follow_up_intent,
                follow_up_entities={"pattern": "clarification_resolution", "tool_name": tool.name, **follow_up_entities},
            )
