"""Stable error codes and the PhenoPilot error type.

Every failure path surfaces a machine-stable ``ErrorCode`` plus a
human-readable message and structured details. Codes are part of the public
contract: never rename or reuse a code, only append.

Code ranges (see memory-bank/issues.md and PRD section 17):

- ``PP-CFG-xxx`` configuration loading / validation
- ``PP-RUN-xxx`` run workspace, paths and artifacts
- ``PP-SCM-xxx`` schema validation
- ``PP-SEC-xxx`` permission / sandbox / policy violations
- ``PP-SES-xxx`` session recovery
- ``PP-BGT-xxx`` budget enforcement
- ``PP-TLS-xxx`` domain tool execution
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    """Stable, machine-parseable error codes. Only append, never reuse."""

    # --- configuration (PP-002) ---
    CONFIG_MISSING = "PP-CFG-001"
    CONFIG_INVALID_JSON = "PP-CFG-002"
    CONFIG_INVALID_FIELD = "PP-CFG-003"
    CONFIG_INVALID_ENV = "PP-CFG-004"
    CONFIG_SECRET_DETECTED = "PP-CFG-005"
    CONFIG_UNSAFE_MODE = "PP-CFG-006"

    # --- run workspace and paths (PP-004) ---
    RUN_WORKSPACE_EXISTS = "PP-RUN-000"
    PATH_OUTSIDE_RUN = "PP-RUN-001"
    PATH_CROSS_RUN = "PP-RUN-002"
    INPUT_PATH_READONLY = "PP-RUN-003"
    PATH_ESCAPE = "PP-RUN-004"
    MANIFEST_CORRUPT = "PP-RUN-005"
    ARTIFACT_MISSING = "PP-RUN-006"

    # --- schema contract (PP-003, PP-015) ---
    SCHEMA_VALIDATION_FAILED = "PP-SCM-001"
    SCHEMA_VERSION_UNSUPPORTED = "PP-SCM-002"

    # --- security policy (PP-008) ---
    PERMISSION_DENIED = "PP-SEC-001"
    SANDBOX_UNAVAILABLE = "PP-SEC-002"
    BASH_COMMAND_DENIED = "PP-SEC-003"
    NETWORK_NOT_PERMITTED = "PP-SEC-004"
    SECRET_DETECTED_IN_PAYLOAD = "PP-SEC-005"
    SUBAGENT_POLICY_VIOLATION = "PP-SEC-006"

    # --- session recovery (PP-010) ---
    SESSION_MAP_CORRUPT = "PP-SES-001"
    SESSION_MISMATCH = "PP-SES-002"
    SESSION_NOT_FOUND = "PP-SES-003"

    # --- budget (PP-012) ---
    BUDGET_TURNS_EXCEEDED = "PP-BGT-001"
    BUDGET_COST_EXCEEDED = "PP-BGT-002"
    BUDGET_TIME_EXCEEDED = "PP-BGT-003"
    BUDGET_TASKS_EXCEEDED = "PP-BGT-004"

    # --- domain tools (PP-005) ---
    TOOL_NOT_FOUND = "PP-TLS-001"
    TOOL_INPUT_INVALID = "PP-TLS-002"
    TOOL_TIMEOUT = "PP-TLS-003"
    TOOL_CANCELLED = "PP-TLS-004"
    TOOL_INTERNAL_ERROR = "PP-TLS-005"
    TOOL_NOT_IDEMPOTENT = "PP-TLS-006"

    # --- vision gate (PP-103, PP-104) ---
    COMPATIBILITY_GATE_REQUIRED = "PP-VIS-001"
    MODEL_INCOMPATIBLE = "PP-VIS-002"
    SCALE_REQUIRED = "PP-VIS-003"

    # --- statistics (PP-107) ---
    DESIGN_NOT_APPROVED = "PP-STA-001"
    ASSUMPTION_VIOLATION = "PP-STA-002"

    # --- training / registry (PP-202, PP-206) ---
    TRAINING_MANIFEST_INVALID = "PP-TRN-001"
    REGISTRATION_NOT_APPROVED = "PP-TRN-002"
    MODEL_THRESHOLD_NOT_MET = "PP-TRN-003"

    # --- scheduling (PP-302) ---
    SCHEDULE_INVALID = "PP-SCH-001"
    SCHEDULE_CONFLICT = "PP-SCH-002"

    # --- agents / delegation (PP-014, PP-015) ---
    AGENT_UNKNOWN = "PP-AGT-001"
    AGENT_POLICY_VIOLATION = "PP-AGT-002"
    DELEGATION_INVALID = "PP-AGT-003"
    SKILL_UNKNOWN = "PP-AGT-004"
    SKILL_VERSION_INCOMPATIBLE = "PP-AGT-005"


class PhenoPilotError(Exception):
    """Base error carrying a stable :class:`ErrorCode` and structured details.

    Messages must never contain secrets; callers should route message text
    through :mod:`phenopilot.security.redaction` when building ``details``.
    """

    def __init__(
        self, code: ErrorCode, message: str, details: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details: dict[str, Any] = details or {}

    def to_dict(self) -> dict[str, Any]:
        """Machine-readable representation used by events and final responses."""
        return {
            "code": self.code.value,
            "message": self.message,
            "details": self.details,
        }

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"[{self.code.value}] {self.message}"
