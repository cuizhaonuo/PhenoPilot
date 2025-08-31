"""Delegation protocol contracts (PP-003, PP-015; PRD 10.6, 10.7).

Every coordinator→subagent delegation carries a :class:`DelegationEnvelope`;
every subagent terminal output is a :class:`SubagentResult`. Both are schema
validated before use; results failing validation never enter the main context.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from phenopilot.schemas.artifacts import ArtifactRef, FailureRecord
from phenopilot.schemas.base import PhenoPilotModel, RunId, TaskId
from phenopilot.schemas.budget import BudgetPolicy


class DelegationEnvelope(PhenoPilotModel):
    """Structured task brief handed to a subagent via the SDK Agent tool."""

    task_id: TaskId
    parent_task_id: TaskId | None = None
    run_id: RunId
    objective: str = Field(min_length=1, max_length=4000)
    context_refs: list[str] = Field(default_factory=list)
    input_artifacts: list[ArtifactRef] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    success_criteria: list[str] = Field(min_length=1)
    expected_output: Literal["SubagentResult"] = "SubagentResult"
    allowed_write_root: str | None = None
    budget: BudgetPolicy | None = None
    deadline_seconds: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _check_write_root_scope(self) -> DelegationEnvelope:
        if self.allowed_write_root is not None:
            root = self.allowed_write_root.rstrip("/")
            run_root = f"runs/{self.run_id}"
            if root != run_root and not root.startswith(run_root + "/"):
                raise ValueError(
                    "allowed_write_root must stay inside runs/<run_id>/ of the envelope's own run"
                )
        return self


class SubagentProvenance(PhenoPilotModel):
    agent_id: str
    tools_used: list[str] = Field(default_factory=list)


class SubagentResult(PhenoPilotModel):
    """Terminal output of a subagent, validated by the coordinator.

    Rules enforced here (PRD 10.7):

    - ``partial`` requires failed items; ``success`` forbids them;
    - ``needs_input``/``needs_approval`` require recommended next actions;
    - large intermediate results must be on disk, only references returned.
    """

    task_id: TaskId
    agent: str = Field(min_length=1, max_length=64)
    status: Literal["success", "partial", "failed", "needs_input", "needs_approval"]
    summary: str = Field(min_length=1, max_length=8000)
    findings: list[str] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    failed_items: list[FailureRecord] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    recommended_next_actions: list[str] = Field(default_factory=list)
    provenance: SubagentProvenance

    @model_validator(mode="after")
    def _check_status_consistency(self) -> SubagentResult:
        if self.status == "partial" and not self.failed_items:
            raise ValueError("status=partial requires failed_items")
        if self.status == "success" and self.failed_items:
            raise ValueError("status=success must not carry failed_items")
        if self.status in {"needs_input", "needs_approval"} and not self.recommended_next_actions:
            raise ValueError(
                f"status={self.status} requires recommended_next_actions for the "
                "coordinator to relay to the user"
            )
        if self.status == "failed" and not (
            self.limitations or self.failed_items or self.recommended_next_actions
        ):
            raise ValueError("status=failed must explain the failure")
        return self


def validate_result_for_envelope(envelope: DelegationEnvelope, result: SubagentResult) -> None:
    """Cross-check a subagent result against its delegation envelope.

    Raises:
        ValueError: if task IDs do not match or write roots were violated.
    """
    if result.task_id != envelope.task_id:
        raise ValueError(
            f"result task_id {result.task_id!r} does not match envelope "
            f"task_id {envelope.task_id!r}"
        )
    for artifact in result.artifacts:
        if envelope.allowed_write_root is not None:
            root = envelope.allowed_write_root.rstrip("/")
            if not (artifact.path == root or artifact.path.startswith(root + "/")):
                raise ValueError(
                    f"artifact {artifact.path!r} escapes allowed_write_root "
                    f"{envelope.allowed_write_root!r}"
                )
