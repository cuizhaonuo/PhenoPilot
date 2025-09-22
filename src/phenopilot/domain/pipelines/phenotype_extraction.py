"""Phenotype extraction pipeline (PP-110; PRD 4.1, 5.6, 12.1).

This module is the deterministic reference implementation of the
``phenotype-extraction`` Skill flow:

    inspect -> list models -> gate -> [approval] -> inference -> traits
            -> [optional metadata merge] -> audit

It exists so that (a) evaluation runs are reproducible without an LLM and
(b) resume semantics are executable: each step is recorded in the run
manifest/events and already-completed non-idempotent steps (inference) are
skipped on re-entry. In production the coordinator agent drives the same
tool sequence; this module never replaces the SDK agent loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from phenopilot.schemas.artifacts import ApprovalRecord
from phenopilot.schemas.final_response import FinalResponse
from phenopilot.schemas.tool_result import ToolResult
from phenopilot.storage.run_workspace import RunWorkspace
from phenopilot.tools import ToolContext, set_tool_run_context
from phenopilot.tools.data import build_inspect_dataset_tool, build_merge_metadata_tool
from phenopilot.tools.vision_tools import (
    build_compute_phenotypic_traits_tool,
    build_list_vision_models_tool,
    build_run_vision_inference_tool,
    build_validate_model_compatibility_tool,
)


@dataclass
class ExtractionParams:
    """Inputs for one phenotype extraction run (PRD 12.1 step 1)."""

    image_dir: str
    registry_path: str = "models/registry.json"
    model_id: str = "arabidopsis_rosette_leaf_segmenter"
    species: str = "arabidopsis"
    organ: str | None = "rosette"
    conditional_approved: bool = False
    scale: dict[str, Any] | None = None
    metadata_path: str | None = None
    join_key: str | None = None
    min_leaf_area_px: int = 20
    skills: tuple[str, ...] = ("phenotype-extraction",)


@dataclass
class ExtractionOutcome:
    response: FinalResponse
    workspace: RunWorkspace
    steps: dict[str, ToolResult] = field(default_factory=dict)


def _record_step(workspace: RunWorkspace, step: str, result: ToolResult) -> None:
    workspace.events.append(
        "pipeline_step",
        {
            "step": step,
            "status": result.status,
            "artifacts": [a.path for a in result.artifacts],
        },
    )


def _has_predictions(workspace: RunWorkspace) -> bool:
    return any(a.path == "predictions/predictions.parquet" for a in workspace.artifact_index())


async def run_phenotype_extraction(
    workspace: RunWorkspace, params: ExtractionParams
) -> ExtractionOutcome:
    """Execute (or resume) the full extraction flow inside ``workspace``."""
    set_tool_run_context(workspace, workspace.root.name)
    steps: dict[str, ToolResult] = {}

    # 1. inspect (idempotent, always refreshed)
    inspect = await build_inspect_dataset_tool().execute(
        {"data_path": params.image_dir}, ToolContext.current()
    )
    steps["inspect"] = inspect
    _record_step(workspace, "inspect", inspect)

    # 2. model selection from the registry
    listing = await build_list_vision_models_tool().execute(
        {
            "registry_path": params.registry_path,
            "task_type": "segmentation",
            "species": params.species,
        },
        ToolContext.current(),
    )
    steps["list_models"] = listing
    _record_step(workspace, "list_models", listing)

    # 3. compatibility gate (blocks incompatible; conditional needs approval)
    gate = await build_validate_model_compatibility_tool().execute(
        {
            "model_id": params.model_id,
            "image_dir": params.image_dir,
            "registry_path": params.registry_path,
            "species": params.species,
            "organ": params.organ,
        },
        ToolContext.current(),
    )
    steps["gate"] = gate
    _record_step(workspace, "gate", gate)
    gate_ref = next((a.path for a in gate.artifacts if "compatibility" in a.path), None)
    if gate.status == "failed":
        return _finish(workspace, steps, "failed", gate.summary, error_code=gate.error_code)
    if gate.status == "needs_approval":
        if not params.conditional_approved:
            return _finish(
                workspace,
                steps,
                "needs_approval",
                "conditional model requires user approval before batch inference",
            )
        _approve(workspace, "conditional model batch inference")

    # 4. inference — non-idempotent at scale: skipped when already done
    if _has_predictions(workspace):
        workspace.events.append("pipeline_step_skipped", {"step": "inference"})
        predictions_ref = "predictions/predictions.parquet"
    else:
        inference = await build_run_vision_inference_tool().execute(
            {
                "model_id": params.model_id,
                "image_dir": params.image_dir,
                "gate_ref": gate_ref or "",
                "registry_path": params.registry_path,
            },
            ToolContext.current(),
        )
        steps["inference"] = inference
        _record_step(workspace, "inference", inference)
        if inference.status not in {"success", "partial"}:
            return _finish(
                workspace, steps, "failed", inference.summary, error_code=inference.error_code
            )
        predictions_ref = next(
            a.path for a in inference.artifacts if a.path.endswith("predictions.parquet")
        )

    # 5. traits (scale only when approved — the schema enforces approval)
    traits = await build_compute_phenotypic_traits_tool().execute(
        {
            "predictions_ref": predictions_ref,
            "registry_path": params.registry_path,
            "min_leaf_area_px": params.min_leaf_area_px,
            "scale": params.scale,
        },
        ToolContext.current(),
    )
    steps["traits"] = traits
    _record_step(workspace, "traits", traits)
    if traits.status not in {"success", "partial"}:
        return _finish(workspace, steps, traits.status, traits.summary)

    # 6. optional metadata merge
    merged_ref: str | None = None
    if params.metadata_path and params.join_key:
        merge = await build_merge_metadata_tool().execute(
            {
                "traits_ref": "tables/traits.parquet",
                "metadata_path": params.metadata_path,
                "join_key_left": "image",
                "join_key_right": params.join_key,
            },
            ToolContext.current(),
        )
        steps["merge"] = merge
        _record_step(workspace, "merge", merge)
        if merge.status != "success":
            return _finish(workspace, steps, merge.status, merge.summary)
        merged_ref = "tables/merged.parquet"

    # 7. audit closes the run
    audit = (
        await __import__(
            "phenopilot.tools.audit_tools", fromlist=["build_validate_run_artifacts_tool"]
        )
        .build_validate_run_artifacts_tool()
        .execute({}, ToolContext.current())
    )
    steps["audit"] = audit
    _record_step(workspace, "audit", audit)

    status = (
        "partial"
        if any(s.status == "partial" for s in steps.values())
        else ("success" if audit.status == "success" else "failed")
    )
    if audit.status == "failed":
        return _finish(workspace, steps, "failed", audit.summary, error_code=audit.error_code)
    return _finish(workspace, steps, status, _summarize(steps, merged_ref))


def _approve(workspace: RunWorkspace, action: str) -> None:
    from datetime import UTC, datetime

    workspace.update_manifest(
        lambda m: m.model_copy(
            update={
                "approvals": [
                    *m.approvals,
                    ApprovalRecord.model_validate(
                        {
                            "action": action,
                            "decision": "approved",
                            "decided_at": datetime.now(UTC),
                        }
                    ),
                ]
            }
        )
    )


def _summarize(steps: dict[str, ToolResult], merged_ref: str | None) -> str:
    inspect = steps.get("inspect")
    traits = steps.get("traits")
    inference = steps.get("inference")
    parts = [
        f"dataset: {inspect.metrics.get('image_count', '?')} images" if inspect else "",
        f"inference: {inference.metrics.get('processed', '?')} ok / "
        f"{inference.metrics.get('failed', 0)} failed"
        if inference
        else "inference: resumed",
        f"traits: {traits.metrics.get('computed', '?')} computed" if traits else "",
        f"merged table: {merged_ref}" if merged_ref else "",
    ]
    return "; ".join(p for p in parts if p)


def _finish(
    workspace: RunWorkspace,
    steps: dict[str, ToolResult],
    status: str,
    summary: str,
    error_code: str | None = None,
) -> ExtractionOutcome:

    manifest_status = {
        "success": "success",
        "partial": "partial",
        "failed": "failed",
        "needs_approval": "running",
        "cancelled": "cancelled",
    }.get(status, "running")
    failed_items = []
    for result in steps.values():
        for failure in result.failed_items:
            failed_items.append(
                {"item": failure.item, "reason": failure.reason, "error_code": failure.error_code}
            )
    _stamp_manifest(workspace, manifest_status, failed_items)
    next_actions: list[str] = []
    if status == "needs_approval":
        next_actions = ["approve the conditional-model batch inference and resume"]
    if status == "failed":
        next_actions = ["inspect reports/audit.json and the failed items, then resume"]

    response = FinalResponse.model_validate(
        {
            "status": status,
            "summary": summary or "phenotype extraction finished",
            "run_id": workspace.root.name,
            "failed_items": [
                {"item": f["item"], "reason": f["reason"], "error_code": f.get("error_code")}
                for f in failed_items
            ],
            "recommended_next_actions": next_actions,
            "error_code": error_code,
            "artifacts": [
                {"type": a.type, "path": a.path, "sha256": a.sha256}
                for a in workspace.artifact_index()
            ],
        }
    )
    workspace.write_final_response(response)
    set_tool_run_context(None, None)
    return ExtractionOutcome(response=response, workspace=workspace, steps=steps)


def _stamp_manifest(
    workspace: RunWorkspace, manifest_status: str, failed_items: list[dict[str, Any]]
) -> None:
    from phenopilot.schemas.artifacts import FailureRecord

    def mutate(manifest: Any) -> Any:
        update: dict[str, Any] = {
            "status": manifest_status,
            "failed_items": [
                *manifest.failed_items,
                *[FailureRecord.model_validate(f) for f in failed_items],
            ],
            "termination_reason": "completed"
            if manifest_status in {"success", "partial"}
            else ("error" if manifest_status == "failed" else "cancelled"),
        }
        if manifest_status != "running":
            update["finished_at"] = manifest.finished_at or datetime.now(UTC)
        return manifest.model_copy(update=update)

    workspace.update_manifest(mutate)
