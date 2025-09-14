"""Model registry: versioned vision model metadata (PP-102; PRD 11.4).

``models/registry.json`` is the single source of truth for model facts.
Records are appended, never overwritten (PP-206); invalid entries fail at
startup with stable errors; weights are recorded by path + hash and are
never committed to the repository.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from phenopilot.schemas.base import PHENOPILOT_SCHEMA_VERSION, PhenoPilotModel, Sha256
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.storage.atomic import atomic_write_json

REGISTRY_SCHEMA_VERSION = "1.0"
TaskType = str  # Literal kept loose here; validated on records


class ModelInputSpec(PhenoPilotModel):
    """Declared input requirements of a model version."""

    modality: str = "rgb"
    channels: int = Field(default=3, ge=1, le=4)
    min_width: int = Field(default=1, ge=1)
    min_height: int = Field(default=1, ge=1)
    preprocessing: list[str] = Field(default_factory=list)


class ModelRegistryRecord(PhenoPilotModel):
    """One model version (PRD 11.4 contract)."""

    model_id: str = Field(min_length=1, max_length=128)
    version: str = Field(min_length=1, max_length=32)
    task_type: str = Field(default="segmentation")
    species: list[str] = Field(default_factory=list)
    organ: str | None = None
    traits: list[str] = Field(default_factory=list)
    class_labels: list[str] = Field(default_factory=list)
    input_spec: ModelInputSpec = Field(default_factory=ModelInputSpec)
    implementation: str = Field(default="synthetic_green_blobs", min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    weight_path: str | None = None
    weight_sha256: Sha256 | None = None
    library_versions: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    license: str = "proprietary"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    registered_by: str = "system"
    status: str = "candidate"
    applicable_domain: str = ""
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_consistency(self) -> ModelRegistryRecord:
        if self.status not in {"candidate", "validated", "deprecated"}:
            raise ValueError(f"invalid model status: {self.status!r}")
        if self.task_type not in {"classification", "segmentation", "regression"}:
            raise ValueError(f"invalid task_type: {self.task_type!r}")
        if self.task_type == "classification" and len(self.class_labels) < 2:
            raise ValueError("classification models need >= 2 class_labels")
        return self


def load_registry(path: Path) -> list[ModelRegistryRecord]:
    """Load and validate the registry file; corrupt/invalid data fails fast."""
    if not path.is_file():
        raise PhenoPilotError(
            ErrorCode.ARTIFACT_MISSING,
            f"model registry not found: {path}",
            {"path": str(path)},
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PhenoPilotError(
            ErrorCode.CONFIG_INVALID_JSON,
            f"model registry is not valid JSON: {exc.msg}",
            {"path": str(path)},
        ) from exc
    if not isinstance(raw, dict) or raw.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        raise PhenoPilotError(
            ErrorCode.SCHEMA_VERSION_UNSUPPORTED,
            "model registry schema_version unsupported or missing",
            {"path": str(path), "found": raw.get("schema_version") if isinstance(raw, dict) else None},
        )
    records: list[ModelRegistryRecord] = []
    seen: set[tuple[str, str]] = set()
    for index, entry in enumerate(raw.get("models", [])):
        try:
            record = ModelRegistryRecord.model_validate(entry)
        except Exception as exc:  # noqa: BLE001 - surfaced with location
            raise PhenoPilotError(
                ErrorCode.SCHEMA_VALIDATION_FAILED,
                f"invalid model registry entry at index {index}",
                {"path": str(path), "index": index, "reason": str(exc)},
            ) from exc
        key = (record.model_id, record.version)
        if key in seen:
            raise PhenoPilotError(
                ErrorCode.SCHEMA_VALIDATION_FAILED,
                f"duplicate model version in registry: {key[0]}@{key[1]}",
                {"path": str(path)},
            )
        seen.add(key)
        records.append(record)
    return records


def append_record(path: Path, record: ModelRegistryRecord) -> None:
    """Append one model version atomically; history is never overwritten."""
    raw: dict[str, Any]
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
    else:
        raw = {"schema_version": REGISTRY_SCHEMA_VERSION, "registry_version": 1, "models": []}
    models = raw.setdefault("models", [])
    if any(m.get("model_id") == record.model_id and m.get("version") == record.version for m in models):
        raise PhenoPilotError(
            ErrorCode.SCHEMA_VALIDATION_FAILED,
            f"model version already registered: {record.model_id}@{record.version}",
            {"model_id": record.model_id, "version": record.version},
        )
    models.append(json.loads(record.model_dump_json()))
    raw["registry_version"] = int(raw.get("registry_version", 1)) + 1
    atomic_write_json(path, raw)


class ModelRegistry:
    """Query API over the registry file (fresh read per call: always current)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def records(self) -> list[ModelRegistryRecord]:
        return load_registry(self.path)

    def list_models(
        self,
        *,
        task_type: str | None = None,
        species: str | None = None,
        status: str | None = "validated",
    ) -> list[ModelRegistryRecord]:
        """Filtered listing; default returns only ``validated`` models (PRD 11.4)."""
        selected = []
        for record in self.records():
            if task_type is not None and record.task_type != task_type:
                continue
            if species is not None and species.lower() not in (
                s.lower() for s in record.species
            ):
                continue
            if status is not None and record.status != status:
                continue
            selected.append(record)
        return sorted(selected, key=lambda r: (r.model_id, r.version))

    def get(self, model_id: str, version: str | None = None) -> ModelRegistryRecord:
        matches = [r for r in self.records() if r.model_id == model_id]
        if version is not None:
            matches = [r for r in matches if r.version == version]
        if not matches:
            raise PhenoPilotError(
                ErrorCode.ARTIFACT_MISSING,
                f"model not found in registry: {model_id}"
                + (f"@{version}" if version else ""),
                {"model_id": model_id, "version": version},
            )
        # latest version wins (records are appended chronologically)
        return matches[-1]
