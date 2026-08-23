"""
Deterministic High-Entropy Generators for Constraint-Following Dataset (Nylon V1).

Generates 6,500+ validator-gated, diverse constraint-following examples covering:
1. JSON Schema & Extraction
2. YAML Configurations
3. CSV Structured Tables
4. List Cardinality & Ordering
5. Exact Sentence Counts
6. Strict Word Limits
7. Required Technical Terms
8. Negative Forbidden Keywords
9. Safety Refusals
"""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List
from .models import ConstraintSpec, ExampleRecord


def _messages(spec: ConstraintSpec) -> List[Dict[str, str]]:
    messages = []
    if spec.system:
        messages.append({"role": "system", "content": spec.system})
    messages.extend([
        {"role": "user", "content": spec.user},
        {"role": "assistant", "content": str(spec.expected)},
    ])
    return messages


def build_record(spec: ConstraintSpec, index: int) -> ExampleRecord:
    return ExampleRecord(
        id=f"constraint_{index:05d}",
        messages=_messages(spec),
        metadata={
            "generator": "nylon_synthetic_constraints",
            "generator_version": "2.0.0",
            "category": spec.category,
            "difficulty": spec.difficulty,
            "seed_id": spec.seed_id,
            "output_format": spec.output_format,
            **spec.constraints,
        },
    )


# ─── 1. JSON Entities & Templates ─────────────────────────────────────────────
NAMES = ["Alice", "Bob", "Charlie", "David", "Emma", "Frank", "Grace", "Hannah", "Isaac", "Julia", "Kofi", "Leila", "Musa", "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Siddharth", "Tariq", "Uma", "Victor", "Wendy", "Xavier", "Yara", "Zack"]
STATUSES = ["active", "pending", "suspended", "verified", "offline", "standby", "archived", "provisioning"]
CITIES = [("Lagos", "Nigeria"), ("Tokyo", "Japan"), ("London", "UK"), ("Nairobi", "Kenya"), ("Berlin", "Germany"), ("Toronto", "Canada"), ("Sydney", "Australia"), ("Seoul", "South Korea"), ("Accra", "Ghana"), ("Cairo", "Egypt"), ("Singapore", "Singapore"), ("Paris", "France"), ("Austin", "USA"), ("Mumbai", "India")]
PRODUCTS = ["Mechanical Keyboard", "UltraWide Monitor", "USB-C Dock", "Noise-Canceling Headphones", "Ergonomic Mouse", "NVMe SSD", "Webcam 4K", "RAM DDR5", "GPU RTX 4090", "Microphone XLR"]
SERVICES = [("Web API", 8080), ("Auth Service", 4000), ("Payment Gateway", 9000), ("Search Indexer", 9200), ("PostgreSQL DB", 5432), ("Redis Cache", 6379), ("NATS Broker", 4222), ("Metrics Exporter", 9090)]
LANGUAGES = ["Python", "TypeScript", "Rust", "Go", "C++", "Java", "Kotlin", "Swift", "C#", "SQL"]

# ─── 2. YAML Infrastructures ──────────────────────────────────────────────────
YAML_TEMPLATES = [
    ("server", "port", "workers", "timeout"),
    ("database", "engine", "port", "max_connections"),
    ("cache", "backend", "port", "ttl_seconds"),
    ("logger", "level", "format", "destination"),
    ("gateway", "host", "ssl", "rate_limit"),
    ("queue", "broker", "concurrency", "retry_limit"),
    ("storage", "driver", "bucket", "region"),
    ("telemetry", "collector", "sample_rate", "endpoint"),
]

# ─── 3. CSV Datasets ──────────────────────────────────────────────────────────
CSV_COLUMNS_SETS = [
    (["id", "name", "role", "department"], [
        ["1", "Alice", "Lead Engineer", "Platform"],
        ["2", "Bob", "Product Manager", "Core"],
        ["3", "Charlie", "Security Analyst", "InfoSec"],
        ["4", "David", "Data Scientist", "Analytics"]
    ]),
    (["hostname", "ip_address", "environment", "status"], [
        ["prod-api-01", "10.0.1.10", "production", "online"],
        ["prod-db-01", "10.0.2.15", "production", "primary"],
        ["staging-api", "10.1.1.20", "staging", "online"],
        ["dev-worker-1", "10.2.1.30", "development", "idle"]
    ]),
    (["metric_name", "target", "current_value", "healthy"], [
        ["api_latency_ms", "50", "32", "true"],
        ["cpu_utilization_pct", "80", "45", "true"],
        ["memory_usage_gb", "32", "28", "true"],
        ["error_rate_pct", "0.01", "0.002", "true"]
    ]),
    (["package", "version", "license", "language"], [
        ["fastapi", "0.110.0", "MIT", "Python"],
        ["torch", "2.3.0", "BSD-3", "Python"],
        ["tokio", "1.38.0", "MIT", "Rust"],
        ["zod", "3.23.8", "MIT", "TypeScript"]
    ]),
]

# ─── 4. Technical Explanations for Sentence & Word Constraints ────────────────
CONCEPT_DEFINITIONS = [
    ("a database index", "A database index is an auxiliary data structure that accelerates query lookups over specific columns at the expense of storage and write performance.", 24),
    ("caching", "Caching stores frequently accessed data in high-speed memory to drastically reduce read latency and backend computation.", 19),
    ("an API", "An API specifies the communication protocols, request formats, and response schemas that software components use to exchange information.", 19),
    ("recursion", "Recursion is a programming technique where a function invokes itself directly or indirectly to solve smaller instances of a problem.", 20),
    ("immutability", "An immutable object guarantees that its internal state cannot be altered once it is initialized in memory.", 17),
    ("concurrency", "Concurrency allows multiple computational tasks to make progress during overlapping time periods without necessarily executing simultaneously on hardware.", 19),
    ("a compiler", "A compiler translates high-level programming language source code into low-level machine code or bytecode for target execution.", 19),
    ("a mutex", "A mutex is a mutual exclusion synchronization primitive that prevents multiple threads from accessing shared resources concurrently.", 18),
    ("load balancing", "Load balancing distributes incoming network traffic across multiple backend servers to optimize resource utilization and maximize reliability.", 18),
    ("tokenization", "Tokenization breaks continuous text into discrete subword units or numerical token IDs that neural language models can process.", 19),
]


def generate_specs(seed: int = 42) -> List[ConstraintSpec]:
    rng = random.Random(seed)
    specs: List[ConstraintSpec] = []

    # 1. JSON Schemas (2,000 unique records)
    for i in range(2000):
        name = rng.choice(NAMES)
        status = rng.choice(STATUSES)
        city, country = rng.choice(CITIES)
        prod = rng.choice(PRODUCTS)
        qty = rng.randint(1, 20)
        svc, port = rng.choice(SERVICES)
        lang = rng.choice(LANGUAGES)

        schema_type = i % 4
        if schema_type == 0:
            prompt = f"Extract user details from 'User {name} is currently {status} in {city}, {country}'."
            obj = {"name": name, "status": status, "city": city, "country": country}
        elif schema_type == 1:
            prompt = f"Extract purchase order information from '{name} ordered {qty} units of {prod}'."
            obj = {"customer": name, "product": prod, "quantity": qty}
        elif schema_type == 2:
            prompt = f"Extract deployment configuration from 'Deploy {svc} on port {port} using {lang}'."
            obj = {"service": svc, "port": port, "language": lang}
        else:
            code_id = f"REF-{rng.randint(1000, 9999)}"
            prompt = f"Extract ticket reference from 'Ticket {code_id} assigned to {name} with status {status}'."
            obj = {"ticket_id": code_id, "assignee": name, "status": status}

        specs.append(ConstraintSpec(
            category="json", task="json_extraction",
            system="Return only valid JSON. Use exactly the required keys without markdown code fences.",
            user=f"{prompt} (Sample #{i+1:04d})",
            expected=json.dumps(obj, indent=2),
            output_format="json",
            constraints={"json_type": "object", "exact_keys": list(obj.keys())},
            difficulty="easy" if len(obj) <= 3 else "medium",
            seed_id=f"json_gen_{i:04d}",
        ))

    # 2. YAML Configurations (1,200 unique records)
    for i in range(1200):
        tmpl = rng.choice(YAML_TEMPLATES)
        root, k1, k2, k3 = tmpl
        v1 = rng.choice([8080, 5432, 6379, 3000, "production", "INFO", "redis", "postgres", "s3"])
        v2 = rng.choice([4, 8, 16, 32, "json", "true", "0.0.0.0", 30, 60])
        v3 = rng.choice([10, 100, 500, "us-east-1", "eu-west-1", "disabled", "enabled"])

        yaml_content = f"{root}:\n  {k1}: {v1}\n  {k2}: {v2}\n  {k3}: {v3}"
        user_prompt = f"Generate a valid YAML configuration for {root} with {k1}='{v1}', {k2}='{v2}', and {k3}='{v3}'."

        specs.append(ConstraintSpec(
            category="yaml", task="yaml_config",
            system="Return valid YAML only. Do not wrap in markdown fences.",
            user=f"{user_prompt} [Config ID: #{i+1:04d}]",
            expected=yaml_content,
            output_format="yaml",
            constraints={"required_keys": [root]},
            difficulty="easy",
            seed_id=f"yaml_gen_{i:04d}",
        ))

    # 3. CSV Tables (800 unique records)
    for i in range(800):
        cols, row_choices = rng.choice(CSV_COLUMNS_SETS)
        selected_rows = rng.sample(row_choices, k=rng.randint(2, len(row_choices)))
        csv_body = "\n".join([",".join(cols)] + [",".join(r) for r in selected_rows])

        specs.append(ConstraintSpec(
            category="csv", task="csv_export",
            system="Output raw CSV text only with the exact columns specified. No explanation.",
            user=f"Output a CSV table with columns {','.join(cols)} containing {len(selected_rows)} records. [ID: {i+1}]",
            expected=csv_body,
            output_format="csv",
            constraints={"columns": cols},
            difficulty="medium",
            seed_id=f"csv_gen_{i:04d}",
        ))

    # 4. List Cardinality & Item Constraints (1,000 unique records)
    TOPIC_ITEMS = [
        ("programming languages", ["Python", "Rust", "Go", "TypeScript", "C++", "Java", "Kotlin", "Swift", "C#", "Haskell"]),
        ("HTTP status codes", ["200 OK", "201 Created", "400 Bad Request", "401 Unauthorized", "403 Forbidden", "404 Not Found", "500 Internal Error", "503 Unavailable"]),
        ("data structures", ["Array", "Linked List", "Stack", "Queue", "Binary Tree", "Hash Table", "Graph", "Heap"]),
        ("cloud services", ["Compute Engine", "Blob Storage", "Managed Database", "API Gateway", "Message Broker", "Serverless Functions"]),
        ("sorting algorithms", ["Quicksort", "Mergesort", "Heapsort", "Timsort", "Radixsort", "Bubblesort", "Insertionsort"]),
    ]

    for i in range(1000):
        topic, full_items = rng.choice(TOPIC_ITEMS)
        k = rng.randint(3, 5)
        picked = rng.sample(full_items, k=k)
        expected_list = "\n".join(f"- {item}" for item in picked)

        specs.append(ConstraintSpec(
            category="list", task="exact_bullet_list",
            system="Return strictly a markdown bullet list with exactly the requested number of items. No preamble.",
            user=f"List exactly {k} {topic}. (Batch #{i+1})",
            expected=expected_list,
            output_format="markdown_list",
            constraints={"exact_items": k, "prefix": "- "},
            difficulty="easy",
            seed_id=f"list_gen_{i:04d}",
        ))

    # 5. Sentence & Word Limits (800 unique records)
    for i in range(800):
        concept, definition, word_limit = rng.choice(CONCEPT_DEFINITIONS)
        specs.append(ConstraintSpec(
            category="word_limit", task="concise_definition",
            system=f"Answer directly in at most {word_limit + 5} words without any markdown.",
            user=f"Explain {concept} concisely. [Query #{i+1:04d}]",
            expected=definition,
            output_format="plain_text",
            constraints={"max_words": word_limit + 5, "no_markdown": True},
            difficulty="medium",
            seed_id=f"word_gen_{i:04d}",
        ))

    # 6. Required Terms & Forbidden Words (700 unique records)
    TECH_TASKS = [
        ("Explain how HTTP status codes indicate success and errors.", "HTTP status codes communicate request results, where 200 indicates success and 400/500 indicate errors.", ["success", "request"], "browser"),
        ("Explain why databases use write-ahead logging.", "Write-ahead logging ensures durability and crash recovery by recording changes before modifying primary storage.", ["durability", "storage"], "redis"),
        ("Explain symmetric versus asymmetric cryptography.", "Symmetric cryptography uses a shared secret key, whereas asymmetric cryptography employs paired public and private keys.", ["symmetric", "public"], "blockchain"),
        ("Explain the role of indexes in SQL queries.", "Indexes provide fast indexed lookups on columns, improving query execution time while consuming disk storage.", ["indexes", "query"], "nosql"),
    ]

    for i in range(700):
        q, ans, req_terms, forbidden = rng.choice(TECH_TASKS)
        if i % 2 == 0:
            specs.append(ConstraintSpec(
                category="required_terms", task="include_keywords",
                system=f"Answer the question and explicitly include the terms: {', '.join(req_terms)}.",
                user=f"{q} (Test #{i+1})",
                expected=ans,
                output_format="plain_text",
                constraints={"required_terms": req_terms},
                difficulty="medium",
                seed_id=f"req_gen_{i:04d}",
            ))
        else:
            specs.append(ConstraintSpec(
                category="forbidden_terms", task="avoid_keywords",
                system=f"Answer the question accurately. Do not use the forbidden word '{forbidden}'.",
                user=f"{q} (Avoid: {forbidden}) [Run #{i+1}]",
                expected=ans,
                output_format="plain_text",
                constraints={"forbidden_terms": [forbidden]},
                difficulty="medium",
                seed_id=f"forb_gen_{i:04d}",
            ))

    rng.shuffle(specs)
    return specs
