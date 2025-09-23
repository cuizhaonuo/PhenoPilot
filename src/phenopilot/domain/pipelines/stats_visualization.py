"""Statistical analysis + visualization pipeline (PP-111; PRD 4.2, 5.6).

Reference implementation of the ``repeated-measures-analysis`` and
``trait-visualization`` Skill flows:

    merged table -> [analysis plan approval] -> statistics -> figures
                 -> audit

Same rationale as the extraction pipeline: deterministic evaluation, and a
concrete resume/boundary semantics. The coordinator agent drives the same
sequence through the SDK in production.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from phenopilot.schemas.final_response import FinalResponse
from phenopilot.schemas.tool_result import ToolResult
from phenopilot.storage.run_workspace import RunWorkspace
from phenopilot.tools import ToolContext, set_tool_run_context
from phenopilot.tools.audit_tools import build_validate_run_artifacts_tool
from phenopilot.tools.create_plot import build_create_plot_tool
from phenopilot.tools.stats_tools import build_run_statistical_analysis_tool


@dataclass
class AnalysisParams:
    table_ref: str = "tables/merged.parquet"
    response: str = "projected_leaf_area"
    group: str = "ecotype"
    time: str | None = None
    subject: str | None = None
    multiple_comparison: str = "tukey"
    plots: tuple[dict[str, Any], ...] = field(default_factory=tuple)


@dataclass
class AnalysisOutcome:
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


def _finish(
    workspace: RunWorkspace, steps: dict[str, ToolResult], status: str, summary: str
) -> AnalysisOutcome:
    from datetime import UTC, datetime

    manifest_status = {
        "success": "success",
        "partial": "partial",
        "failed": "failed",
        "needs_approval": "running",
        "cancelled": "cancelled",
    }.get(status, "running")
    response = FinalResponse.model_validate(
        {
            "status": status,
            "summary": summary,
            "run_id": workspace.root.name,
            "recommended_next_actions": (
                ["review tables/statistics.csv"]
                if status == "success"
                else (
                    ["approve the analysis plan and resume"] if status == "needs_approval" else []
                )
            ),
            "artifacts": [
                {"type": a.type, "path": a.path, "sha256": a.sha256}
                for a in workspace.artifact_index()
            ],
        }
    )

    def mutate(manifest: Any) -> Any:
        update: dict[str, Any] = {
            "status": manifest_status,
            "termination_reason": "completed" if status == "success" else "error",
        }
        if manifest_status != "running":
            update["finished_at"] = manifest.finished_at or datetime.now(UTC)
        return manifest.model_copy(update=update)

    workspace.update_manifest(mutate)
    workspace.write_final_response(response)
    set_tool_run_context(None, None)
    return AnalysisOutcome(response=response, workspace=workspace, steps=steps)


async def run_statistics_and_visualization(
    workspace: RunWorkspace, params: AnalysisParams, *, plan_approved: bool = True
) -> AnalysisOutcome:
    """Execute (or resume) statistics + visualization inside ``workspace``."""
    set_tool_run_context(workspace, workspace.root.name)
    steps: dict[str, ToolResult] = {}

    stats_tool = build_run_statistical_analysis_tool()
    design: dict[str, Any] = {
        "kind": "group_comparison",
        "response": params.response,
        "group": params.group,
    }
    if params.subject and params.time:
        design = {
            "kind": "repeated_measures",
            "response": params.response,
            "group": params.group,
            "subject": params.subject,
            "time": params.time,
        }
    statistics = await stats_tool.execute(
        {
            "table_ref": params.table_ref,
            "design": design,
            "multiple_comparison": params.multiple_comparison,
            "plan_approved": plan_approved,
        },
        ToolContext.current(),
    )
    steps["statistics"] = statistics
    _record_step(workspace, "statistics", statistics)
    if statistics.status != "success":
        return _finish(workspace, steps, statistics.status, statistics.summary)

    plot_tool = build_create_plot_tool()
    for index, plot_args in enumerate(params.plots):
        merged_args = {"data_ref": params.table_ref, "overwrite_approved": True, **plot_args}
        plot = await plot_tool.execute(merged_args, ToolContext.current())
        steps[f"plot_{index}"] = plot
        _record_step(workspace, f"plot_{index}", plot)
        if plot.status not in {"success", "needs_approval"}:
            return _finish(workspace, steps, plot.status, plot.summary)

    audit = await build_validate_run_artifacts_tool().execute({}, ToolContext.current())
    steps["audit"] = audit
    _record_step(workspace, "audit", audit)
    if audit.status != "success":
        return _finish(workspace, steps, "failed", audit.summary)

    stats_table = workspace.read_artifact_table("tables/statistics.csv")
    return _finish(
        workspace,
        steps,
        "success",
        f"analysis complete: {len(stats_table)} statistical rows, "
        f"{len(params.plots)} figures; non-causal boundary stated",
    )
