"""Domain schemas: Pydantic contracts shared by tools, runtime and storage."""

from __future__ import annotations

from phenopilot.schemas.artifacts import (
    ApprovalRecord,
    ArtifactRef,
    FailureRecord,
    ToolProvenance,
)
from phenopilot.schemas.base import (
    PHENOPILOT_SCHEMA_VERSION,
    PhenoPilotModel,
    RelativePath,
    RunId,
    SessionId,
    Sha256,
    TaskId,
)
from phenopilot.schemas.budget import BudgetDecision, BudgetPolicy, BudgetUsage, TerminationReason
from phenopilot.schemas.delegation import (
    DelegationEnvelope,
    SubagentProvenance,
    SubagentResult,
    validate_result_for_envelope,
)
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.schemas.final_response import FinalResponse
from phenopilot.schemas.json_schema import CONTRACT_MODELS, export_json_schemas, json_schema_for
from phenopilot.schemas.run_manifest import (
    InputRecord,
    ModelRecord,
    RunEnvironment,
    RunManifest,
    RunStatus,
    ScaleRecord,
    SkillUsageRecord,
    ToolInvocationRecord,
)
from phenopilot.schemas.tool_result import ToolResult, ToolStatus

__all__ = [
    "CONTRACT_MODELS",
    "PHENOPILOT_SCHEMA_VERSION",
    "ApprovalRecord",
    "ArtifactRef",
    "BudgetDecision",
    "BudgetPolicy",
    "BudgetUsage",
    "DelegationEnvelope",
    "ErrorCode",
    "FailureRecord",
    "FinalResponse",
    "InputRecord",
    "ModelRecord",
    "PhenoPilotError",
    "PhenoPilotModel",
    "RelativePath",
    "RunEnvironment",
    "RunId",
    "RunManifest",
    "RunStatus",
    "ScaleRecord",
    "SessionId",
    "Sha256",
    "SkillUsageRecord",
    "SubagentProvenance",
    "SubagentResult",
    "TaskId",
    "TerminationReason",
    "ToolInvocationRecord",
    "ToolProvenance",
    "ToolResult",
    "ToolStatus",
    "export_json_schemas",
    "json_schema_for",
    "validate_result_for_envelope",
]
