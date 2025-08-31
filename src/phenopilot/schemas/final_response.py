"""FinalResponse contract — the structured terminal output (PP-003, PRD 13.2)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from phenopilot.schemas.artifacts import ApprovalRecord, ArtifactRef, FailureRecord
from phenopilot.schemas.base import PhenoPilotModel, RunId, SessionId

FinalStatus = Literal[
    "success",
    "partial",
    "failed",
    "needs_input",
    "needs_approval",
    "cancelled",
]


class FinalResponse(PhenoPilotModel):
    """Structured terminal response for every run; saved as final_response.json.

    Validation rules:

    - ``success`` must not carry failed items;
    - ``partial`` must carry failed items;
    - ``failed``/``cancelled`` must explain why in ``limitations`` or an error;
    - ``needs_input``/``needs_approval`` must contain concrete next actions.
    """

    status: FinalStatus
    summary: str = Field(min_length=1, max_length=8000)
    findings: list[str] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    failed_items: list[FailureRecord] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    approvals: list[ApprovalRecord] = Field(default_factory=list)
    session_id: SessionId | None = None
    run_id: RunId
    recommended_next_actions: list[str] = Field(default_factory=list)
    error_code: str | None = None

    @model_validator(mode="after")
    def _check_status_consistency(self) -> FinalResponse:
        if self.status == "success" and self.failed_items:
            raise ValueError("status=success must not carry failed_items")
        if self.status == "partial" and not self.failed_items:
            raise ValueError("status=partial requires failed_items")
        if self.status in {"failed", "cancelled"} and not (
            self.limitations or self.error_code or self.recommended_next_actions
        ):
            raise ValueError(
                f"status={self.status} must explain the outcome in limitations, "
                "error_code or recommended_next_actions"
            )
        if self.status in {"needs_input", "needs_approval"} and not self.recommended_next_actions:
            raise ValueError(
                f"status={self.status} requires recommended_next_actions telling "
                "the user what to provide or approve"
            )
        if self.status == "success" and self.error_code:
            raise ValueError("status=success must not carry an error_code")
        return self
