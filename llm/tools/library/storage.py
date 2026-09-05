"""
Storage & Files Domain Tool Contracts: 5 Production-grade file management schemas,
upload, download, metadata inspection, and cloud blob storage.
"""

from typing import List
from ..contract import (
    ArgumentProvenance,
    BehavioralPolicy,
    RecoveryAction,
    RecoveryEdge,
    SimulatedError,
    ToolContract,
)


UPLOAD_FILE = ToolContract(
    name="upload_file",
    domain="storage",
    description="Upload a document, image, or report to secure cloud storage.",
    parameters={
        "type": "object",
        "properties": {
            "filename": {
                "type": "string",
                "description": "Destination filename with extension (e.g. 'invoice_102.pdf').",
            },
            "content_base64": {
                "type": "string",
                "description": "Base64-encoded file payload or raw text content.",
            },
            "folder": {
                "type": "string",
                "description": "Target folder or bucket prefix (e.g. 'receipts', 'reports').",
            },
            "is_public": {
                "type": "boolean",
                "description": "Whether to generate a publicly accessible CDN URL (default: false).",
            },
        },
        "required": ["filename", "content_base64"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "filename": ArgumentProvenance.USER_EXPLICIT,
            "content_base64": ArgumentProvenance.EITHER,
            "folder": ArgumentProvenance.USER_EXPLICIT,
            "is_public": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="create",
        is_idempotent=False,
        retry_safe=False,
        mandatory_information_keys={"filename", "content_base64"},
    ),
    sample_success_payload={
        "file_id": "file_881920xa",
        "filename": "invoice_102.pdf",
        "size_bytes": 45210,
        "storage_uri": "s3://company-vault/receipts/invoice_102.pdf",
    },
    simulated_errors=[
        SimulatedError(
            status_code=413,
            error_code="PAYLOAD_TOO_LARGE",
            message="Uploaded file exceeds 50MB single-object limit.",
            expected_recovery=RecoveryAction.REPORT_FAILURE,
        ),
    ],
    compatible_predecessors=[],
    compatible_successors=["get_file_metadata", "download_file"],
)


DOWNLOAD_FILE = ToolContract(
    name="download_file",
    domain="storage",
    description="Retrieve the raw content or signed download URL of an existing stored file by ID.",
    parameters={
        "type": "object",
        "properties": {
            "file_id": {
                "type": "string",
                "description": "The unique file identifier (e.g. file_881920xa).",
            },
        },
        "required": ["file_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "file_id": ArgumentProvenance.EITHER,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"file_id"},
    ),
    sample_success_payload={
        "file_id": "file_881920xa",
        "filename": "invoice_102.pdf",
        "signed_url": "https://storage.cdn.com/secure/invoice_102.pdf?token=exp_1725580800",
        "mime_type": "application/pdf",
        "expires_in_seconds": 3600,
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="FILE_NOT_FOUND",
            message="No file found matching file_id 'file_unknown'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["list_files", "upload_file"],
    compatible_successors=[],
    recovery_edge=RecoveryEdge(
        fallback_tool="list_files",
        fallback_args={"folder": "exports"},
        resolved_param="file_id",
        recovered_id="fil_88291",
    ),
)


LIST_FILES = ToolContract(
    name="list_files",
    domain="storage",
    description="List stored files in a folder, optionally filtered by file extension.",
    parameters={
        "type": "object",
        "properties": {
            "folder": {
                "type": "string",
                "description": "Folder or directory path to inspect.",
            },
            "extension": {
                "type": "string",
                "description": "Optional file extension filter (e.g. 'pdf', 'csv', 'png').",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of files to return (default: 20).",
            },
        },
        "required": ["folder"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "folder": ArgumentProvenance.EITHER,
            "extension": ArgumentProvenance.USER_EXPLICIT,
            "limit": ArgumentProvenance.USER_EXPLICIT,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"folder"},
    ),
    sample_success_payload={
        "folder": "receipts",
        "files": [
            {"file_id": "file_881920xa", "filename": "invoice_102.pdf", "size_bytes": 45210},
            {"file_id": "file_881921xb", "filename": "invoice_103.pdf", "size_bytes": 52190},
        ],
        "total_count": 2,
    },
    simulated_errors=[],
    compatible_predecessors=[],
    compatible_successors=["download_file", "delete_file"],
)


DELETE_FILE = ToolContract(
    name="delete_file",
    domain="storage",
    description="Permanently delete a file from cloud storage.",
    parameters={
        "type": "object",
        "properties": {
            "file_id": {
                "type": "string",
                "description": "The unique file ID to permanently delete.",
            },
        },
        "required": ["file_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "file_id": ArgumentProvenance.EITHER,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="destructive",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"file_id"},
    ),
    sample_success_payload={
        "file_id": "file_881920xa",
        "deleted": True,
        "status": "success",
    },
    simulated_errors=[
        SimulatedError(
            status_code=404,
            error_code="FILE_NOT_FOUND",
            message="Cannot delete nonexistent file: 'file_unknown'.",
            expected_recovery=RecoveryAction.ASK_USER,
        ),
    ],
    compatible_predecessors=["list_files"],
    compatible_successors=[],
    recovery_edge=RecoveryEdge(
        fallback_tool="list_files",
        fallback_args={"folder": "exports"},
        resolved_param="file_id",
        recovered_id="fil_88291",
    ),
)


GET_FILE_METADATA = ToolContract(
    name="get_file_metadata",
    domain="storage",
    description="Fetch file metadata including checksum, size, creation date, and MIME type without downloading content.",
    parameters={
        "type": "object",
        "properties": {
            "file_id": {
                "type": "string",
                "description": "Unique file ID.",
            },
        },
        "required": ["file_id"],
    },
    policy=BehavioralPolicy(
        provenance_rules={
            "file_id": ArgumentProvenance.EITHER,
        },
        conditional_dependencies=[],
        mutually_exclusive=[],
        side_effect="read_only",
        is_idempotent=True,
        retry_safe=True,
        mandatory_information_keys={"file_id"},
    ),
    sample_success_payload={
        "file_id": "file_881920xa",
        "filename": "invoice_102.pdf",
        "size_bytes": 45210,
        "content_type": "application/pdf",
        "md5_checksum": "e2fc714c4727ee9395f324cd2e7f331f",
        "created_at": 1725495000,
    },
    simulated_errors=[],
    compatible_predecessors=["upload_file", "list_files"],
    compatible_successors=["download_file"],
    recovery_edge=RecoveryEdge(
        fallback_tool="list_files",
        fallback_args={"folder": "exports"},
        resolved_param="file_id",
        recovered_id="fil_88291",
    ),
)


STORAGE_TOOLS: List[ToolContract] = [
    UPLOAD_FILE,
    DOWNLOAD_FILE,
    LIST_FILES,
    DELETE_FILE,
    GET_FILE_METADATA,
]
