"""ToolResult contract — the universal domain tool response (PP-003, PRD 11.1)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from phenopilot.schemas.artifacts import ArtifactRef, FailureRecord, ToolProvenance
from phenopilot.schemas.base import PhenoPilotModel

ToolStatus = Literal["success", "partial", "failed", "needs_input", "needs_approval"]

#: JSON-compatible scalar metrics only; large arrays belong in artifacts.
MetricValue = int | float | str | bool


class ToolResult(PhenoPilotModel):
    """Universal tool response envelope.

    Rules enforced here (PRD 11.1):

    - ``partial`` requires at least one ``failed_items`` entry;
    - ``failed`` must not fabricate success artifacts (empty ``artifacts``);
    - ``needs_input``/``needs_approval`` must say what is missing in ``summary``.
    """

    status: ToolStatus
    summary: str = Field(min_length=1, max_length=4000)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    metrics: dict[str, MetricValue] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    failed_items: list[FailureRecord] = Field(default_factory=list)
    provenance: ToolProvenance
    error_code: str | None = None

    @model_validator(mode="after")
    def _check_status_consistency(self) -> ToolResult:
        if self.status == "partial" and not self.failed_items:
            raise ValueError("status=partial requires at least one failed_items entry")
        if self.status == "failed" and self.artifacts:
            raise ValueError("status=failed must not return artifacts")
        if self.status == "failed" and not self.error_code:
            raise ValueError("status=failed requires a stable error_code")
        if self.status != "failed" and self.error_code:
            raise ValueError("error_code is only allowed on status=failed")
        if self.status in {"needs_input", "needs_approval"} and len(self.summary) < 10:
            raise ValueError(
                "status=needs_input/needs_approval requires a summary describing "
                "what is missing or what needs approval"
            )
        return self

    def to_sdk_content(self) -> dict[str, Any]:
        """Render as SDK MCP tool content: short JSON payload, no large data."""
        return {
            "content": [{"type": "text", "text": self.model_dump_json()}],
            "is_error": self.status in {"failed", "needs_input", "needs_approval"},
        }
