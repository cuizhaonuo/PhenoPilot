"""Model compatibility gate (PP-103; PRD FR-05, 4.1).

The gate compares the structured model record against a structured data
summary — never model names or prose. Verdicts:

- ``compatible``: all declared constraints satisfied;
- ``conditional``: usable after explicit user approval (listed reasons);
- ``incompatible``: inference must not start (PRD FR-05).

The verdict record is persisted as an artifact; ``run_vision_inference``
requires a valid gate artifact reference, making bypass structurally
impossible from the tool layer.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import Field

from phenopilot.models.registry import ModelRegistryRecord
from phenopilot.schemas.base import PHENOPILOT_SCHEMA_VERSION, PhenoPilotModel

Verdict = Literal["compatible", "conditional", "incompatible"]


class DatasetVisualSummary(PhenoPilotModel):
    """Structured summary of the image data to check against a model."""

    image_count: int = Field(ge=0)
    extensions: list[str] = Field(default_factory=list)
    min_width: int = Field(default=0, ge=0)
    min_height: int = Field(default=0, ge=0)
    modality: str = "rgb"
    species: str | None = None
    organ: str | None = None


class CompatibilityVerdictRecord(PhenoPilotModel):
    """Persisted gate decision; the reference run_vision_inference requires."""

    schema_version: Literal["1.0"] = PHENOPILOT_SCHEMA_VERSION
    check_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    model_id: str
    model_version: str
    verdict: Verdict
    reasons: list[str] = Field(default_factory=list)
    required_approvals: list[str] = Field(default_factory=list)

    def to_artifact(self) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_artifact_text(cls, text: str) -> CompatibilityVerdictRecord:
        return cls.model_validate_json(text)


def evaluate_compatibility(
    record: ModelRegistryRecord, summary: DatasetVisualSummary
) -> CompatibilityVerdictRecord:
    """Pure, deterministic gate evaluation (unit-testable without I/O)."""
    reasons: list[str] = []
    approvals: list[str] = []
    verdict: Verdict = "compatible"

    def downgrade(to: Verdict, reason: str, approval: str | None = None) -> None:
        nonlocal verdict
        rank = {"compatible": 0, "conditional": 1, "incompatible": 2}
        if rank[to] > rank[verdict]:
            verdict = to
        reasons.append(reason)
        if approval:
            approvals.append(approval)

    # 1. lifecycle status
    if record.status == "deprecated":
        downgrade("incompatible", f"model {record.model_id}@{record.version} is deprecated")
    elif record.status == "candidate":
        downgrade(
            "conditional",
            "model is a candidate (not yet validated); small-sample check required",
            "use candidate model",
        )

    # 2. modality / channels
    if summary.modality != record.input_spec.modality:
        downgrade(
            "incompatible",
            f"modality mismatch: data is {summary.modality}, model expects "
            f"{record.input_spec.modality}",
        )

    # 3. resolution
    if summary.min_width and summary.min_height:
        if summary.min_width < record.input_spec.min_width // 2 or (
            summary.min_height < record.input_spec.min_height // 2
        ):
            downgrade(
                "incompatible",
                f"images below half the model's minimum resolution "
                f"({summary.min_width}x{summary.min_height} vs "
                f"{record.input_spec.min_width}x{record.input_spec.min_height})",
            )
        elif (
            summary.min_width < record.input_spec.min_width
            or summary.min_height < record.input_spec.min_height
        ):
            downgrade(
                "conditional",
                "some images are smaller than the model minimum; upscaling quality risk",
                "accept resolution upscale",
            )

    # 4. species / organ applicability
    if summary.species:
        if record.species and summary.species.lower() not in (s.lower() for s in record.species):
            downgrade(
                "incompatible",
                f"species {summary.species!r} is outside the model's applicable "
                f"domain {record.species}",
            )
        elif not record.species:
            downgrade(
                "conditional",
                "model declares no species scope; cross-domain transfer risk",
                "accept unknown species scope",
            )
    if summary.organ and record.organ and summary.organ.lower() != record.organ.lower():
        downgrade(
            "conditional",
            f"organ mismatch: data {summary.organ!r} vs model {record.organ!r}",
            "accept organ mismatch",
        )

    return CompatibilityVerdictRecord(
        model_id=record.model_id,
        model_version=record.version,
        verdict=verdict,
        reasons=reasons,
        required_approvals=approvals,
    )


def load_gate_record(artifact_path: str) -> CompatibilityVerdictRecord:
    """Load and validate a gate artifact used to authorize inference."""
    from pathlib import Path

    text = Path(artifact_path).read_text(encoding="utf-8")
    return CompatibilityVerdictRecord.from_artifact_text(text)
