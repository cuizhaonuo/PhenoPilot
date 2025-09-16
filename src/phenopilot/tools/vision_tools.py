"""Vision domain tools (PP-102..PP-105; PRD 11.2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from pydantic import Field

from phenopilot.domain.vision.adapters import build_adapter
from phenopilot.domain.vision.gate import (
    DatasetVisualSummary,
    evaluate_compatibility,
)
from phenopilot.domain.vision.traits import ALGORITHMS_VERSION, SEGMENTATION_TRAITS, measure_mask
from phenopilot.models.registry import ModelRegistry
from phenopilot.schemas.base import PhenoPilotModel
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.schemas.tool_result import ToolResult
from phenopilot.tools.base import DomainTool, ToolContext

LIST_MODELS_VERSION = "1.0.0"
GATE_VERSION = "1.0.0"
INFERENCE_VERSION = "1.0.0"
TRAITS_VERSION = "1.0.0"


class _RegistryInput(PhenoPilotModel):
    """Shared input: where the model registry lives."""

    registry_path: str = Field(default="models/registry.json")


class ListVisionModelsInput(_RegistryInput):
    task_type: str | None = None
    species: str | None = None
    include_candidates: bool = False


async def _list_models_handler(args: ListVisionModelsInput, ctx: ToolContext) -> ToolResult:
    registry = ModelRegistry(Path(args.registry_path))
    status = None if args.include_candidates else "validated"
    records = registry.list_models(task_type=args.task_type, species=args.species, status=status)
    listing = [
        {
            "model_id": record.model_id,
            "version": record.version,
            "task_type": record.task_type,
            "species": record.species,
            "traits": record.traits,
            "status": record.status,
            "applicable_domain": record.applicable_domain,
            "limitations": record.limitations,
            "metrics": record.metrics,
        }
        for record in records
    ]
    artifact = ctx.write_artifact(
        "reports/vision_models.json",
        (json.dumps({"models": listing}, indent=2, sort_keys=True) + "\n").encode(),
    )
    return ToolResult.model_validate(
        {
            "status": "success",
            "summary": f"{len(listing)} model(s) matched"
            + ("" if status is None else " (validated only)"),
            "metrics": {"model_count": len(listing)},
            "artifacts": [{"type": "report", "path": artifact}],
            "provenance": {"tool": "list_vision_models", "tool_version": LIST_MODELS_VERSION},
        }
    )


def build_list_vision_models_tool(registry_path: str | None = None) -> DomainTool:
    return DomainTool(
        name="list_vision_models",
        description=(
            "Query the versioned vision model registry by task type, species "
            "and validation status; returns candidate models with versions, "
            "applicable domains and limitations."
        ),
        input_model=ListVisionModelsInput,
        handler=_list_models_handler,
        version=LIST_MODELS_VERSION,
        read_only=True,
        idempotent=True,
    )


# --------------------------------------------------------------------- #
# validate_model_compatibility (PP-103)
# --------------------------------------------------------------------- #
class ValidateModelCompatibilityInput(_RegistryInput):
    model_id: str = Field(min_length=1)
    model_version: str | None = None
    image_dir: str = Field(min_length=1)
    species: str | None = None
    organ: str | None = None
    modality: str = "rgb"


async def _gate_handler(args: ValidateModelCompatibilityInput, ctx: ToolContext) -> ToolResult:
    from phenopilot.tools.data.inspect_dataset import IMAGE_SUFFIXES, _check_image

    registry = ModelRegistry(Path(args.registry_path))
    try:
        record = registry.get(args.model_id, args.model_version)
    except PhenoPilotError as exc:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": exc.message,
                "error_code": ErrorCode.ARTIFACT_MISSING.value,
                "provenance": {
                    "tool": "validate_model_compatibility",
                    "tool_version": GATE_VERSION,
                },
            }
        )

    image_dir = Path(args.image_dir)
    if not image_dir.is_dir():
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": f"image directory not found: {args.image_dir}",
                "error_code": ErrorCode.ARTIFACT_MISSING.value,
                "provenance": {
                    "tool": "validate_model_compatibility",
                    "tool_version": GATE_VERSION,
                },
            }
        )

    files = sorted(
        p for p in image_dir.glob("**/*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()
    )
    if not files:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": f"no image files under {args.image_dir}",
                "error_code": ErrorCode.ARTIFACT_MISSING.value,
                "provenance": {
                    "tool": "validate_model_compatibility",
                    "tool_version": GATE_VERSION,
                },
            }
        )

    widths, heights = [], []
    for path in files:
        record_img = _check_image(path)
        if not record_img.get("corrupt"):
            widths.append(int(record_img["width"]))
            heights.append(int(record_img["height"]))

    summary = DatasetVisualSummary(
        image_count=len(files),
        extensions=sorted({p.suffix.lower() for p in files}),
        min_width=min(widths) if widths else 0,
        min_height=min(heights) if heights else 0,
        modality=args.modality,
        species=args.species,
        organ=args.organ,
    )
    verdict = evaluate_compatibility(record, summary)
    artifact = ctx.write_artifact(
        f"reports/compatibility_{record.model_id}_{record.version}_{verdict.check_id[:8]}.json",
        verdict.to_artifact().encode(),
    )
    if verdict.verdict == "incompatible":
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": f"incompatible: {'; '.join(verdict.reasons) or 'unspecified'}",
                "error_code": ErrorCode.MODEL_INCOMPATIBLE.value,
                "artifacts": [{"type": "report", "path": artifact}],
                "provenance": {
                    "tool": "validate_model_compatibility",
                    "tool_version": GATE_VERSION,
                },
            }
        )
    status = "success" if verdict.verdict == "compatible" else "needs_approval"
    return ToolResult.model_validate(
        {
            "status": status,
            "summary": (
                f"{verdict.verdict}: {record.model_id}@{record.version} vs "
                f"{len(files)} images; reasons: {'; '.join(verdict.reasons) or 'none'}"
            ),
            "metrics": {"verdict": verdict.verdict, "image_count": len(files)},
            "warnings": verdict.reasons,
            "artifacts": [{"type": "report", "path": artifact}],
            "provenance": {"tool": "validate_model_compatibility", "tool_version": GATE_VERSION},
        }
    )


def build_validate_model_compatibility_tool() -> DomainTool:
    return DomainTool(
        name="validate_model_compatibility",
        description=(
            "Compatibility gate: compare a model version's structured input "
            "spec against the dataset summary. Returns a persisted verdict "
            "(compatible/conditional/incompatible); incompatible blocks "
            "inference, conditional requires explicit approval."
        ),
        input_model=ValidateModelCompatibilityInput,
        handler=_gate_handler,
        version=GATE_VERSION,
        read_only=True,
        idempotent=True,
        timeout_seconds=600.0,
    )


# --------------------------------------------------------------------- #
# run_vision_inference (PP-104)
# --------------------------------------------------------------------- #
class RunVisionInferenceInput(_RegistryInput):
    model_id: str = Field(min_length=1)
    model_version: str | None = None
    image_dir: str = Field(min_length=1)
    gate_ref: str = Field(min_length=1, description="compatibility verdict artifact")
    batch_size: int = Field(default=8, ge=1)
    device: str = "cpu"


def _iter_images(image_dir: Path) -> list[Path]:
    from phenopilot.tools.data.inspect_dataset import IMAGE_SUFFIXES

    return sorted(
        p for p in image_dir.glob("**/*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()
    )


async def _inference_handler(args: RunVisionInferenceInput, ctx: ToolContext) -> ToolResult:
    provenance = {"tool": "run_vision_inference", "tool_version": INFERENCE_VERSION}

    # --- gate enforcement (PP-103: bypass is structurally rejected) ---
    try:
        gate = ctx.workspace.load_artifact_json(args.gate_ref) if ctx.workspace else None
    except (OSError, ValueError):
        gate = None
    if gate is None:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": "no compatibility gate record; run "
                "validate_model_compatibility first (bypass is not permitted)",
                "error_code": ErrorCode.COMPATIBILITY_GATE_REQUIRED.value,
                "provenance": provenance,
            }
        )
    if gate.get("verdict") == "incompatible":
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": "gate verdict is incompatible; inference refused",
                "error_code": ErrorCode.MODEL_INCOMPATIBLE.value,
                "provenance": provenance,
            }
        )
    if gate.get("verdict") == "conditional":
        approvals = {
            a.decision for a in (ctx.workspace.read_manifest().approvals if ctx.workspace else [])
        }
        if "approved" not in approvals:
            return ToolResult.model_validate(
                {
                    "status": "needs_approval",
                    "summary": "conditional model requires user approval before batch inference",
                    "provenance": provenance,
                }
            )

    registry = ModelRegistry(Path(args.registry_path))
    try:
        record = registry.get(args.model_id, args.model_version)
    except PhenoPilotError as exc:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": exc.message,
                "error_code": ErrorCode.ARTIFACT_MISSING.value,
                "provenance": provenance,
            }
        )

    image_dir = Path(args.image_dir)
    images = _iter_images(image_dir)
    if not images:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": f"no image files under {args.image_dir}",
                "error_code": ErrorCode.ARTIFACT_MISSING.value,
                "provenance": provenance,
            }
        )

    adapter = build_adapter(record)
    rows: list[dict[str, Any]] = []
    failed_items: list[dict[str, str]] = []
    warnings: list[str] = []
    confidences: list[float] = []

    import hashlib

    preprocessing_hash = hashlib.sha256(
        json.dumps(record.input_spec.model_dump(), sort_keys=True).encode()
    ).hexdigest()

    for image_path in images:
        try:
            with Image.open(image_path) as img:
                array = np.asarray(img.convert("RGB"))
        except Exception as exc:
            failed_items.append(
                {"item": image_path.name, "reason": f"unreadable image: {type(exc).__name__}"}
            )
            continue
        try:
            prediction = adapter(array, image_path.name)
        except Exception as exc:
            failed_items.append(
                {"item": image_path.name, "reason": f"prediction failed: {type(exc).__name__}"}
            )
            continue

        row: dict[str, Any] = {"image": image_path.name, "task_type": prediction.task_type}
        if prediction.task_type == "segmentation" and prediction.mask is not None:
            mask_name = f"{image_path.stem}_mask.png"
            import cv2

            mask_path = ctx.write_artifact(
                f"predictions/masks/{mask_name}",
                cv2.imencode(".png", prediction.mask * 255)[1].tobytes(),
            )
            row["mask_path"] = mask_path
            row["mask_coverage"] = round(float(prediction.mask.mean()), 6)
        if prediction.label is not None:
            row["label"] = prediction.label
        if prediction.confidence is not None:
            row["confidence"] = prediction.confidence
            confidences.append(prediction.confidence)
        if prediction.value is not None:
            row["value"] = prediction.value
        rows.append(row)

    predictions_frame = pd.DataFrame(rows).sort_values("image").reset_index(drop=True)
    table_path = ctx.write_artifact(
        "predictions/predictions.parquet",
        _frame_to_bytes(predictions_frame),
    )
    metrics: dict[str, Any] = {
        "processed": len(rows),
        "failed": len(failed_items),
        "model_id": record.model_id,
        "model_version": record.version,
        "preprocessing_sha256": preprocessing_hash,
    }
    if confidences:
        metrics["mean_confidence"] = round(float(np.mean(confidences)), 4)

    status = "partial" if failed_items else "success"
    if failed_items:
        warnings.append("some samples failed; see failed_items")
    return ToolResult.model_validate(
        {
            "status": status,
            "summary": (
                f"inference with {record.model_id}@{record.version}: "
                f"{len(rows)} ok, {len(failed_items)} failed"
            ),
            "metrics": metrics,
            "warnings": warnings,
            "failed_items": failed_items,
            "artifacts": [
                {"type": "prediction", "path": table_path},
                {"type": "report", "path": args.gate_ref},
            ],
            "provenance": provenance,
        }
    )


def _frame_to_bytes(frame: pd.DataFrame) -> bytes:
    import io

    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def build_run_vision_inference_tool() -> DomainTool:
    return DomainTool(
        name="run_vision_inference",
        description=(
            "Batch visual inference (segmentation/classification/regression) "
            "with a registered model. Requires a compatibility gate artifact; "
            "per-sample failures produce partial results, never a lost batch."
        ),
        input_model=RunVisionInferenceInput,
        handler=_inference_handler,
        version=INFERENCE_VERSION,
        read_only=False,
        destructive=False,
        idempotent=True,
        timeout_seconds=3600.0,
    )


# --------------------------------------------------------------------- #
# compute_phenotypic_traits (PP-105)
# --------------------------------------------------------------------- #
class ScaleInput(PhenoPilotModel):
    value: float = Field(gt=0)
    unit: str = Field(min_length=1, max_length=32)
    source: str = Field(min_length=1, max_length=256)
    approved: bool = False


class ComputeTraitsInput(_RegistryInput):
    predictions_ref: str = Field(min_length=1)
    traits: list[str] = Field(default_factory=lambda: list(SEGMENTATION_TRAITS))
    min_leaf_area_px: int = Field(default=20, ge=1)
    scale: ScaleInput | None = None


async def _traits_handler(args: ComputeTraitsInput, ctx: ToolContext) -> ToolResult:
    provenance = {"tool": "compute_phenotypic_traits", "tool_version": TRAITS_VERSION}
    if args.scale is not None and not args.scale.approved:
        return ToolResult.model_validate(
            {
                "status": "needs_approval",
                "summary": "physical scale conversion requires explicit user approval",
                "provenance": provenance,
            }
        )
    frame = _read_frame_ref(args.predictions_ref)
    if frame.empty:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": "no predictions to compute traits from",
                "error_code": ErrorCode.ARTIFACT_MISSING.value,
                "provenance": provenance,
            }
        )

    area_unit = "px^2" if args.scale is None else f"{args.scale.unit}^2"
    length_unit = "px" if args.scale is None else args.scale.unit

    rows: list[dict[str, Any]] = []
    failed_items: list[dict[str, str]] = []
    warnings: list[str] = []
    import cv2

    for _, row in frame.iterrows():
        mask_path = row.get("mask_path")
        if not isinstance(mask_path, str) or not mask_path:
            failed_items.append(
                {
                    "item": str(row.get("image", "?")),
                    "reason": "no segmentation mask in prediction row",
                }
            )
            continue
        try:
            encoded = cv2.imread(_resolve_ref(mask_path), cv2.IMREAD_GRAYSCALE)
        except Exception as exc:
            failed_items.append(
                {
                    "item": str(row.get("image", "?")),
                    "reason": f"mask unreadable: {type(exc).__name__}",
                }
            )
            continue
        if encoded is None:
            failed_items.append({"item": str(row.get("image", "?")), "reason": "mask file missing"})
            continue
        mask = (encoded > 127).astype(np.uint8)
        measured = measure_mask(mask, min_leaf_area=args.min_leaf_area_px)
        if measured.empty:
            warnings.append(f"empty mask for {row.get('image', '?')}; excluded from trait values")

        scale_value = args.scale.value if args.scale is not None else 1.0
        trait_row: dict[str, Any] = {"image": row.get("image")}
        if "leaf_count" in args.traits:
            trait_row["leaf_count"] = measured.leaf_count
        if "average_leaf_area" in args.traits:
            trait_row["average_leaf_area"] = round(measured.average_leaf_area * scale_value**2, 4)
        if "projected_leaf_area" in args.traits:
            trait_row["projected_leaf_area"] = round(
                measured.projected_leaf_area * scale_value**2, 4
            )
        if "plant_diameter" in args.traits:
            trait_row["plant_diameter"] = round(measured.plant_diameter * scale_value, 4)
        if "plant_perimeter" in args.traits:
            trait_row["plant_perimeter"] = round(measured.plant_perimeter * scale_value, 4)
        if "compactness" in args.traits:
            trait_row["compactness"] = measured.compactness
        if "solidity" in args.traits:
            trait_row["solidity"] = measured.solidity
        rows.append(trait_row)

    traits_frame = pd.DataFrame(rows).sort_values("image").reset_index(drop=True)
    table_path = ctx.write_artifact("tables/traits.parquet", _frame_to_bytes(traits_frame))

    unit_record = {
        "area_unit": area_unit,
        "length_unit": length_unit,
        "algorithms_version": ALGORITHMS_VERSION,
        "scale_approved": bool(args.scale and args.scale.approved),
    }
    units_path = ctx.write_artifact(
        "tables/traits_units.json",
        (json.dumps(unit_record, indent=2, sort_keys=True) + "\n").encode(),
    )

    status = "partial" if failed_items else "success"
    if args.scale is None:
        warnings.append("pixel units only: no approved scale provided")
    return ToolResult.model_validate(
        {
            "status": status,
            "summary": (
                f"traits computed for {len(rows)} sample(s) "
                f"(algorithms v{ALGORITHMS_VERSION}, area unit {area_unit})"
            ),
            "metrics": {"computed": len(rows), "failed": len(failed_items)},
            "warnings": warnings,
            "failed_items": failed_items,
            "artifacts": [
                {"type": "table", "path": table_path},
                {"type": "report", "path": units_path},
            ],
            "provenance": provenance,
        }
    )


def _resolve_ref(path: str) -> str:
    """Artifact refs are run-relative; resolve against the bound workspace."""
    if Path(path).is_absolute() and Path(path).exists():
        return path
    workspace = ToolContext.current().workspace
    if workspace is not None:
        candidate = workspace.root / path
        if candidate.exists():
            return str(candidate)
    return path


def _read_frame_ref(path: str) -> pd.DataFrame:
    return pd.read_parquet(_resolve_ref(path))


def build_compute_phenotypic_traits_tool() -> DomainTool:
    return DomainTool(
        name="compute_phenotypic_traits",
        description=(
            "Compute versioned phenotypic traits from segmentation or "
            "regression predictions. Pixel units unless an approved scale is "
            "supplied; empty masks are flagged, never silently dropped."
        ),
        input_model=ComputeTraitsInput,
        handler=_traits_handler,
        version=TRAITS_VERSION,
        read_only=True,
        idempotent=True,
        timeout_seconds=1800.0,
    )
