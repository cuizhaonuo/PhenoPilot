"""RunManifest contract — the scientific run record of truth (PP-003, PP-004).

PRD section 15: ``runs/<run_id>/manifest.json`` records run identity, inputs,
models, tool invocations, approvals, scale/units, artifacts, failures, budget
usage and the termination reason. The manifest is updated by a single writer
via the run workspace; contracts here define its shape.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from phenopilot.schemas.artifacts import (
    ApprovalRecord,
    ArtifactRef,
    FailureRecord,
)
from phenopilot.schemas.base import PhenoPilotModel, RunId, SessionId, Sha256
from phenopilot.schemas.budget import BudgetUsage, TerminationReason

RunStatus = Literal[
    "running",
    "success",
    "partial",
    "failed",
    "cancelled",
    "budget_exceeded",
]

CompatibilityVerdict = Literal["compatible", "conditional", "incompatible"]

InputKind = Literal[
    "image_dir",
    "image",
    "table",
    "metadata",
    "model_weights",
    "document",
    "other",
]

TERMINAL_RUN_STATUSES: frozenset[str] = frozenset(
    {"success", "partial", "failed", "cancelled", "budget_exceeded"}
)


class InputRecord(PhenoPilotModel):
    """One read-only research input consumed by the run."""

    path: str = Field(min_length=1)
    kind: InputKind = "other"
    sha256: Sha256 | None = None
    sample_count: int | None = Field(default=None, ge=0)
    notes: str | None = None


class ModelRecord(PhenoPilotModel):
    """A vision model version used (or considered) by the run."""

    model_id: str = Field(min_length=1, max_length=128)
    version: str = Field(min_length=1, max_length=32)
    weight_path: str | None = None
    weight_sha256: Sha256 | None = None
    task_type: Literal["classification", "segmentation", "regression"] | None = None
    compatibility: CompatibilityVerdict | None = None
    approval: ApprovalRecord | None = None


class ToolInvocationRecord(PhenoPilotModel):
    """One domain tool invocation appended to the manifest."""

    tool: str
    tool_version: str
    parameters_sha256: Sha256 | None = None
    seed: int | None = None
    started_at: datetime
    finished_at: datetime | None = None
    status: Literal["running", "success", "partial", "failed", "cancelled"] = "running"
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    error_code: str | None = None


class ScaleRecord(PhenoPilotModel):
    """Physical scale used for unit conversion; requires explicit approval."""

    value: float = Field(gt=0)
    unit: str = Field(min_length=1, max_length=32)
    source: str = Field(min_length=1, max_length=256)
    approved: bool = False

    @model_validator(mode="after")
    def _check_approval(self) -> ScaleRecord:
        if not self.approved:
            raise ValueError("physical scale conversion requires explicit user approval")
        return self


class SkillUsageRecord(PhenoPilotModel):
    """A Skill loaded during the run, pinned by version (PRD 19.2)."""

    name: str = Field(min_length=1, max_length=64)
    version: str = Field(min_length=1, max_length=32)
    path: str | None = None


class RunEnvironment(PhenoPilotModel):
    """Execution environment snapshot for reproducibility."""

    python_version: str
    sdk_version: str
    platform: str
    dependency_lock_sha256: Sha256 | None = None
    cuda_version: str | None = None


class RunManifest(PhenoPilotModel):
    """Single-writer manifest for one run workspace."""

    run_id: RunId
    session_id: SessionId | None = None
    parent_run_id: RunId | None = None
    created_at: datetime
    finished_at: datetime | None = None
    status: RunStatus = "running"
    goal: str = Field(min_length=1, max_length=8000)
    confirmed_inputs: list[str] = Field(default_factory=list)

    inputs: list[InputRecord] = Field(default_factory=list)
    models: list[ModelRecord] = Field(default_factory=list)
    tools: list[ToolInvocationRecord] = Field(default_factory=list)
    approvals: list[ApprovalRecord] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)

    skills: list[SkillUsageRecord] = Field(default_factory=list)
    scale: ScaleRecord | None = None
    join_keys: list[str] = Field(default_factory=list)
    statistical_methods: list[str] = Field(default_factory=list)
    seed: int | None = None

    failed_items: list[FailureRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    usage: BudgetUsage = Field(default_factory=BudgetUsage)
    termination_reason: TerminationReason | None = None
    environment: RunEnvironment | None = None

    @model_validator(mode="after")
    def _check_lifecycle_consistency(self) -> RunManifest:
        if self.status in TERMINAL_RUN_STATUSES:
            if self.finished_at is None:
                raise ValueError(f"terminal status {self.status!r} requires finished_at")
            if not self.termination_reason:
                raise ValueError(f"terminal status {self.status!r} requires termination_reason")
            if self.status == "partial" and not self.failed_items:
                raise ValueError("status=partial requires failed_items")
            if self.status == "success" and self.failed_items:
                raise ValueError("status=success must not carry failed_items")
        else:
            if self.finished_at is not None:
                raise ValueError("non-terminal status must not carry finished_at")
        if self.parent_run_id == self.run_id:
            raise ValueError("run cannot be its own parent")
        return self
