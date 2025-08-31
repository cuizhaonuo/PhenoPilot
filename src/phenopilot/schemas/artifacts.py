"""Shared artifacts, failure, approval and provenance contracts (PP-003)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import field_validator

from phenopilot.schemas.base import PhenoPilotModel, RelativePath, Sha256

ArtifactType = Literal[
    "table",
    "image",
    "prediction",
    "mask",
    "figure",
    "report",
    "log",
    "model",
    "manifest",
    "other",
]


class ArtifactRef(PhenoPilotModel):
    """Reference to a produced artifact; large payloads live on disk."""

    type: ArtifactType = "other"
    path: RelativePath
    sha256: Sha256 | None = None
    produced_by: str | None = None
    status: Literal["pending", "complete", "failed"] = "complete"

    @field_validator("path")
    @classmethod
    def _path_must_be_workspace_relative(cls, value: str) -> str:
        if "\\" in value:
            raise ValueError("artifact paths must use forward slashes")
        segments = value.split("/")
        if any(segment in {"..", "."} for segment in segments):
            raise ValueError("artifact paths must not contain traversal segments")
        return value


class FailureRecord(PhenoPilotModel):
    """One failed item, preserved verbatim; never dropped from summaries."""

    item: str
    reason: str
    error_code: str | None = None


class ApprovalRecord(PhenoPilotModel):
    """One human approval or denial decision."""

    action: str
    decision: Literal["approved", "denied"]
    decided_at: datetime
    requested_by: str | None = None
    decided_by: Literal["user"] = "user"
    reason: str | None = None


class ToolProvenance(PhenoPilotModel):
    """Provenance block required on every tool result (PRD 11.1)."""

    tool: str
    tool_version: str
    run_id: str | None = None
    invocation_id: str | None = None
