"""
Web & Search Domain Tool Contracts: 4 Production-grade web scraping schemas,
search queries, table extraction, and clean article parsing.
"""

from typing import List
from ..contract import (
    ArgumentProvenance,
    BehavioralPolicy,
    RecoveryAction,
    SimulatedError,
    ToolContract,
)


SEARCH_WEB = ToolContract(
    name="search_web",
    domain="web",
    description="Query search engine indices for relevant live articles, websites, and documentation.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Keywords or search phrase (e.g. 'Stripe API idempotency keys').",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of search snippet results (default: 5).",
            },
        },
        "required": ["query"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "query": ArgumentProvenance.USER_EXPLICIT,
            "max_results": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"query"},
    ),
    sample_success_payload={
        "query": "Stripe API idempotency keys",
        "results": [
            {
                "title": "Idempotent Requests - Stripe Documentation",
                "url": "https://docs.stripe.com/api/idempotent_requests",
                "snippet": "The API supports idempotency for safely retrying requests without accidentally performing the same operation twice.",
            }
        ],
    },
    simulated_errors=[],
    compatible_predecessors=[],
    compatible_successors=["fetch_webpage", "scrape_article_text"],
)


FETCH_WEBPAGE = ToolContract(
    name="fetch_webpage",
    domain="web",
    description="Download and render the textual content of a public URL.",
    parameters={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The exact HTTP or HTTPS URL to load.",
            },
            "extract_mode": {
                "type": "string",
                "enum": ["markdown", "text", "html"],
                "description": "Format for returned document body (default: 'markdown').",
            },
        },
        "required": ["url"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "url": ArgumentProvenance.EITHER,
            "extract_mode": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"url"},
    ),
    sample_success_payload={
        "url": "https://docs.stripe.com/api/idempotent_requests",
        "status_code": 200,
        "content": "# Idempotent Requests\n\nStripe idempotency works by saving the resulting status code...",
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="URL_NOT_FOUND",
            message="HTTP 404: The requested webpage was not found on the remote server.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
        SimulatedError(
            status_code=403,
            error_code="SCRAPING_BLOCKED",
            message="HTTP 403 Forbidden: Cloudflare / WAF blocked automated access.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
    compatible_predecessors=["search_web"],
    compatible_successors=["extract_table_data"],
)


EXTRACT_TABLE_DATA = ToolContract(
    name="extract_table_data",
    domain="web",
    description="Parse HTML tables from a webpage into structured JSON arrays of rows and headers.",
    parameters={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The URL containing the data table.",
            },
            "table_index": {
                "type": "integer",
                "description": "Index of table on page (0 for first table, default: 0).",
            },
        },
        "required": ["url"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "url": ArgumentProvenance.EITHER,
            "table_index": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"url"},
    ),
    sample_success_payload={
        "url": "https://finance.example.com/rates",
        "headers": ["Currency", "Exchange Rate", "Change"],
        "rows": [
            ["EUR", "1.085", "+0.002"],
            ["GBP", "1.295", "-0.001"],
        ],
    },
    simulated_errors=[
        SimulatedError(
            status_code=400,
            error_code="NO_TABLES_FOUND",
            message="No <table> HTML elements were discovered on the target page.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
    compatible_predecessors=["fetch_webpage"],
    compatible_successors=[],
)


SCRAPE_ARTICLE_TEXT = ToolContract(
    name="scrape_article_text",
    domain="web",
    description="Extract main body prose from news, blogs, and tutorials, automatically stripping ads and navigation headers.",
    parameters={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Article URL to scrape.",
            },
        },
        "required": ["url"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "url": ArgumentProvenance.EITHER,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"url"},
    ),
    sample_success_payload={
        "title": "Understanding Modern Transformers",
        "author": "Dr. E. Vance",
        "published_date": "2026-08-10",
        "body": "Transformer neural networks operate by routing attention across token representations...",
    },
    simulated_errors=[],
    compatible_predecessors=["search_web"],
    compatible_successors=[],
)


WEB_TOOLS: List[ToolContract] = [
    SEARCH_WEB,
    FETCH_WEBPAGE,
    EXTRACT_TABLE_DATA,
    SCRAPE_ARTICLE_TEXT,
]
