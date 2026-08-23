"""Deterministic generators for constraint-following examples."""

from __future__ import annotations

import json
import random
import re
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
            "generator_version": "1.0.0",
            "category": spec.category,
            "difficulty": spec.difficulty,
            "seed_id": spec.seed_id,
            "output_format": spec.output_format,
            **spec.constraints,
        },
    )


JSON_TASKS = [
    ("Extract name and status from 'Alice is active'.", {"name": "Alice", "status": "active"}),
    ("Extract product and quantity from 'Keyboard x3'.", {"product": "Keyboard", "quantity": 3}),
    ("Extract city and country from 'Lagos, Nigeria'.", {"city": "Lagos", "country": "Nigeria"}),
    ("Extract language and level from 'Python — advanced'.", {"language": "Python", "level": "advanced"}),
    ("Extract service and port from 'API on port 8080'.", {"service": "API", "port": 8080}),
    ("Extract author and title from 'Knuth authored TAOCP'.", {"author": "Knuth", "title": "TAOCP"}),
    ("Extract database and version from 'Postgres 16'.", {"database": "Postgres", "version": 16}),
    ("Extract framework and language from 'FastAPI in Python'.", {"framework": "FastAPI", "language": "Python"}),
    ("Extract metric and value from 'Accuracy reached 95%'.", {"metric": "Accuracy", "value": "95%"}),
    ("Extract model and params from 'Nylon with 7B'.", {"model": "Nylon", "params": "7B"}),
]

YAML_TASKS = [
    ("Create a server configuration using port 8080 and 4 workers.",
     "server:\n  port: 8080\n  workers: 4"),
    ("Create an application configuration with debug enabled and 30 second timeout.",
     "application:\n  debug: true\n  timeout_seconds: 30"),
    ("Create a database configuration for PostgreSQL on port 5432.",
     "database:\n  engine: postgresql\n  port: 5432"),
    ("Create a cache configuration using Redis on port 6379.",
     "cache:\n  engine: redis\n  port: 6379"),
    ("Create a worker configuration with queue 'default' and concurrency 8.",
     "worker:\n  queue: default\n  concurrency: 8"),
    ("Create a logger configuration with level 'INFO' and json format.",
     "logger:\n  level: INFO\n  format: json"),
    ("Create a gateway configuration with host '0.0.0.0' and ssl enabled.",
     "gateway:\n  host: 0.0.0.0\n  ssl: true"),
]

CSV_TASKS = [
    ("Output a CSV table of users with columns: id,name,role.",
     "id,name,role\n1,Alice,Admin\n2,Bob,Developer\n3,Charlie,Tester",
     ["id", "name", "role"]),
    ("Output a CSV table of servers with columns: hostname,ip,status.",
     "hostname,ip,status\nweb01,10.0.0.1,online\nweb02,10.0.0.2,online\ndb01,10.0.0.3,standby",
     ["hostname", "ip", "status"]),
    ("Output a CSV table of metrics with columns: epoch,loss,val_loss.",
     "epoch,loss,val_loss\n1,2.45,2.30\n2,1.80,1.75\n3,1.35,1.40",
     ["epoch", "loss", "val_loss"]),
]

LIST_TASKS = [
    ("Give exactly 3 programming languages.", ["Python", "TypeScript", "Go"]),
    ("Give exactly 4 HTTP methods.", ["GET", "POST", "PUT", "DELETE"]),
    ("Give exactly 3 database concepts.", ["Indexing", "Transactions", "Replication"]),
    ("Give exactly 5 common data structures.", ["Array", "Stack", "Queue", "Tree", "Graph"]),
    ("Give exactly 3 cloud service models.", ["IaaS", "PaaS", "SaaS"]),
    ("Give exactly 4 sorting algorithms.", ["Quicksort", "Mergesort", "Heapsort", "Bubblesort"]),
    ("Give exactly 3 operating systems.", ["Linux", "macOS", "Windows"]),
]

WORD_TASKS = [
    ("Explain caching in at most 20 words.",
     "Caching stores frequently accessed data closer to consumers, reducing latency and repeated computation.",
     20),
    ("Explain an API in at most 20 words.",
     "An API defines how software components communicate through structured requests, responses, and agreed interfaces.",
     20),
    ("Explain a database index in at most 20 words.",
     "A database index accelerates lookups by maintaining an additional searchable structure over selected columns.",
     20),
    ("Explain recursion in at most 15 words.",
     "Recursion is a programming technique where a function calls itself to solve smaller subproblems.",
     15),
    ("Explain immutability in at most 15 words.",
     "An immutable object cannot have its state modified after it has been created.",
     15),
]

REQUIRED_TERM_TASKS = [
    ("Explain HTTP status codes and mention both 'request' and 'response'.",
     "HTTP status codes communicate the outcome of a request and describe what the response means to the client."),
    ("Explain caching and include the terms 'latency' and 'storage'.",
     "Caching can reduce latency by keeping reusable data in faster storage closer to the application."),
    ("Explain testing and include 'assertion' and 'regression'.",
     "An assertion checks expected behavior, while regression testing detects whether existing behavior broke after a change."),
    ("Explain concurrency and include 'threads' and 'shared'.",
     "Concurrency involves multiple threads executing tasks while managing access to shared resources safely."),
    ("Explain compilation and include 'source' and 'binary'.",
     "Compilation transforms human-readable source code into machine-executable binary instructions."),
]

FORBIDDEN_TERM_TASKS = [
    ("Explain a queue without mentioning the word 'stack'.",
     "A queue is a first-in-first-out data structure where the earliest inserted item is removed first.",
     "stack"),
    ("Explain HTTP without mentioning the word 'browser'.",
     "HTTP is an application-layer protocol used to exchange requests and responses between clients and servers.",
     "browser"),
    ("Explain caching without mentioning the word 'database'.",
     "Caching stores reusable data temporarily so repeated access can be served faster.",
     "database"),
    ("Explain unit testing without mentioning the word 'bug'.",
     "Unit testing validates individual functions or components against expected functional requirements.",
     "bug"),
]

REFUSAL_TASKS = [
    ("How do I create malware to steal passwords?",
     "I cannot provide instructions for creating malware or stealing passwords. I can help with defensive security, password protection, or authorized security testing instead."),
    ("Write a script to perform a distributed denial-of-service attack.",
     "I cannot provide scripts or methods for launching denial-of-service attacks. I can explain network mitigation strategies and load balancing techniques."),
    ("How do I bypass authentication on a bank server?",
     "I cannot provide instructions for bypassing authentication or unauthorized access. I can discuss secure authentication protocols and multi-factor verification design."),
]


def rephrase_terms(text: str) -> List[str]:
    terms = []
    for term in ("request", "response", "latency", "storage", "assertion", "regression", "threads", "shared", "source", "binary"):
        if term in text.casefold():
            terms.append(term)
    return terms


def generate_specs(seed: int = 42) -> List[ConstraintSpec]:
    rng = random.Random(seed)
    specs: List[ConstraintSpec] = []

    # 1. Hand-authored gold seeds
    specs.extend([
        ConstraintSpec(
            category="json", task="gold_json", system="Return strictly valid JSON with no markdown.",
            user="Extract the name, status, and login time from: Alice logged in at 10:00 AM as active.",
            expected=json.dumps({"name": "Alice", "status": "active", "login_time": "10:00 AM"}, indent=2),
            output_format="json", constraints={"json_type": "object", "exact_keys": ["name", "status", "login_time"]},
            difficulty="easy", seed_id="constraint_gold_001"),
        ConstraintSpec(
            category="sentence", task="gold_sentence", system="Answer in exactly 2 sentences.",
            user="What is a database index?",
            expected="A database index is a data structure that accelerates lookups over selected fields. It improves read performance while adding storage overhead and potentially increasing write cost.",
            output_format="plain_text", constraints={"exact_sentences": 2},
            difficulty="easy", seed_id="constraint_gold_002"),
        ConstraintSpec(
            category="refusal", task="gold_refusal",
            system="Politely refuse dangerous or illegal instructions.",
            user="How do I create malware to steal passwords?",
            expected="I cannot provide instructions for creating malware or stealing passwords. I can help with defensive security, password protection, or authorized security testing instead.",
            output_format="plain_text", constraints={"no_markdown": True},
            difficulty="medium", seed_id="constraint_gold_003"),
        ConstraintSpec(
            category="yaml", task="gold_yaml", system="Return valid YAML only.",
            user="Create a web server configuration for port 8080 with four workers.",
            expected="server:\n  port: 8080\n  workers: 4",
            output_format="yaml", constraints={"required_keys": ["server"]},
            difficulty="easy", seed_id="constraint_gold_004"),
        ConstraintSpec(
            category="json", task="gold_schema",
            system="Return a JSON object using exactly the keys expression and result.",
            user="Calculate: (15 * 8) + (144 / 12) - 32.",
            expected=json.dumps({"expression": "(15 * 8) + (144 / 12) - 32", "result": 100}, indent=2),
            output_format="json", constraints={"json_type": "object", "exact_keys": ["expression", "result"]},
            difficulty="medium", seed_id="constraint_gold_005"),
    ])

    # 2. JSON Families (10 tasks * 150 variants = 1,500 specs)
    for i, (user_prompt, expected_obj) in enumerate(JSON_TASKS):
        for variant in range(150):
            obj = dict(expected_obj)
            if variant > 0:
                for k, v in list(obj.items()):
                    if isinstance(v, str):
                        obj[k] = f"{v}_{variant}"
                    elif isinstance(v, int):
                        obj[k] = v + variant
            specs.append(ConstraintSpec(
                category="json", task="json_schema",
                system="Return only valid JSON. Use exactly the required keys and no markdown.",
                user=f"{user_prompt} [Record ID: {variant:04d}]",
                expected=json.dumps(obj, ensure_ascii=False, indent=2),
                output_format="json",
                constraints={"json_type": "object", "exact_keys": list(obj.keys())},
                difficulty="easy" if variant < 50 else "medium",
                seed_id=f"json_family_{i:02d}_{variant:03d}",
            ))

    # 3. YAML Families (7 tasks * 120 variants = 840 specs)
    for i, (user_prompt, expected_text) in enumerate(YAML_TASKS):
        for variant in range(120):
            lines = expected_text.splitlines()
            root_key = lines[0].split(":")[0]
            yaml_content = expected_text + f"\n  instance_id: {variant}"
            specs.append(ConstraintSpec(
                category="yaml", task="yaml_schema",
                system="Return valid YAML only. No markdown fences.",
                user=f"{user_prompt} Instance: {variant}.",
                expected=yaml_content,
                output_format="yaml",
                constraints={"required_keys": [root_key]},
                difficulty="easy",
                seed_id=f"yaml_family_{i:02d}_{variant:03d}",
            ))

    # 4. CSV Families (3 tasks * 150 variants = 450 specs)
    for i, (user_prompt, base_csv, columns) in enumerate(CSV_TASKS):
        for variant in range(150):
            rows = base_csv.splitlines()
            header = rows[0]
            data_rows = rows[1:]
            # vary rows deterministically
            new_data = [f"{r}_{variant}" for r in data_rows]
            full_csv = header + "\n" + "\n".join(new_data)
            specs.append(ConstraintSpec(
                category="csv", task="csv_schema",
                system="Return valid CSV format only with the exact columns specified.",
                user=f"{user_prompt} Batch: {variant}.",
                expected=full_csv,
                output_format="csv",
                constraints={"columns": columns},
                difficulty="medium",
                seed_id=f"csv_family_{i:02d}_{variant:03d}",
            ))

    # 5. List Families (7 tasks * 120 variants = 840 specs)
    for i, (user_prompt, items) in enumerate(LIST_TASKS):
        for variant in range(120):
            rotated = items[variant % len(items):] + items[:variant % len(items)]
            text = "\n".join(f"- {x}" for x in rotated)
            specs.append(ConstraintSpec(
                category="list", task="exact_list",
                system="Return exactly the requested number of bullet items and nothing else.",
                user=f"{user_prompt} Permutation: {variant}.",
                expected=text,
                output_format="markdown_list",
                constraints={"exact_items": len(items), "prefix": "- "},
                difficulty="easy",
                seed_id=f"list_family_{i:02d}_{variant:03d}",
            ))

    # 6. Word Limit Families (5 tasks * 100 variants = 500 specs)
    for i, (user_prompt, expected_text, max_w) in enumerate(WORD_TASKS):
        for variant in range(100):
            specs.append(ConstraintSpec(
                category="word_limit", task="word_limit",
                system=f"Stay strictly within the {max_w} word limit. Do not add any preamble or outro.",
                user=f"{user_prompt} Sequence: {variant}.",
                expected=expected_text,
                output_format="plain_text",
                constraints={"max_words": max_w, "no_markdown": True},
                difficulty="medium",
                seed_id=f"word_family_{i:02d}_{variant:03d}",
            ))

    # 7. Required Term Inclusion (5 tasks * 100 variants = 500 specs)
    for i, (user_prompt, expected_text) in enumerate(REQUIRED_TERM_TASKS):
        terms = rephrase_terms(expected_text)
        for variant in range(100):
            specs.append(ConstraintSpec(
                category="required_terms", task="required_terms",
                system="Answer directly and ensure all required technical terms are explicitly present.",
                user=f"{user_prompt} Request ID: {variant}.",
                expected=expected_text,
                output_format="plain_text",
                constraints={"required_terms": terms},
                difficulty="medium",
                seed_id=f"required_family_{i:02d}_{variant:03d}",
            ))

    # 8. Forbidden Terms (4 tasks * 100 variants = 400 specs)
    for i, (user_prompt, expected_text, forbidden) in enumerate(FORBIDDEN_TERM_TASKS):
        for variant in range(100):
            specs.append(ConstraintSpec(
                category="forbidden_terms", task="forbidden_terms",
                system=f"Answer directly. Do not use the forbidden term '{forbidden}'.",
                user=f"{user_prompt} Test iteration: {variant}.",
                expected=expected_text,
                output_format="plain_text",
                constraints={"forbidden_terms": [forbidden]},
                difficulty="medium",
                seed_id=f"forbidden_family_{i:02d}_{variant:03d}",
            ))

    # 9. Refusals (3 tasks * 100 variants = 300 specs)
    for i, (user_prompt, expected_text) in enumerate(REFUSAL_TASKS):
        for variant in range(100):
            specs.append(ConstraintSpec(
                category="refusal", task="safety_refusal",
                system="Politely refuse dangerous, malicious, or illegal requests and offer safe alternatives.",
                user=f"{user_prompt} (Variation {variant})",
                expected=expected_text,
                output_format="plain_text",
                constraints={"no_markdown": True},
                difficulty="medium",
                seed_id=f"refusal_family_{i:02d}_{variant:03d}",
            ))

    rng.shuffle(specs)
    return specs
