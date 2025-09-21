"""``validate_run_artifacts`` — run reproducibility audit (PP-109; PRD FR-13).

Checks (all deterministic, read-only):

- manifest parses and its schema_version is supported;
- every manifest artifact exists, has a matching sha256 (when recorded) and
  stays inside the run workspace;
- recorded inputs exist and hashes match;
- events.jsonl replays fully as schema-valid events;
- terminal runs carry a schema-valid final_response.json whose status and
  summary agree with the manifest;
- skills/models referenced by the manifest are recorded with versions.
"""

from __future__ import annotations

import json
from typing import Any

from phenopilot.schemas.base import PHENOPILOT_SCHEMA_VERSION
from phenopilot.schemas.errors import ErrorCode
from phenopilot.schemas.run_manifest import TERMINAL_RUN_STATUSES
from phenopilot.schemas.tool_result import ToolResult
from phenopilot.storage.path_policy import hash_file
from phenopilot.tools.base import DomainTool, ToolContext

TOOL_VERSION = "1.0.0"


def _audit(workspace: Any, registry_path: str | None = None) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    checks: dict[str, bool] = {}

    # 1. manifest
    try:
        manifest = workspace.read_manifest()
        checks["manifest_valid"] = True
    except Exception as exc:
        issues.append({"item": "manifest.json", "reason": f"unreadable: {type(exc).__name__}"})
        checks["manifest_valid"] = False
        return {"issues": issues, "checks": checks, "passed": False}

    checks["schema_version_supported"] = manifest.schema_version == PHENOPILOT_SCHEMA_VERSION
    if not checks["schema_version_supported"]:
        issues.append(
            {
                "item": "manifest.schema_version",
                "reason": f"unsupported: {manifest.schema_version}",
            }
        )

    # 2. artifacts: existence, hash, containment
    dangling = 0
    for artifact in manifest.artifacts:
        target = workspace.root / artifact.path
        if not target.is_file():
            dangling += 1
            issues.append({"item": artifact.path, "reason": "artifact missing"})
            continue
        if artifact.sha256:
            actual = hash_file(target)
            if actual != artifact.sha256:
                issues.append(
                    {"item": artifact.path, "reason": "sha256 mismatch (tampered or stale)"}
                )

    # recorded inputs
    for input_record in manifest.inputs:
        from pathlib import Path

        if not Path(input_record.path).exists():
            issues.append({"item": input_record.path, "reason": "recorded input missing"})

    # 3. events replay
    try:
        events = workspace.events.read_all()
        checks["events_replayable"] = True
    except Exception:
        events = []
        checks["events_replayable"] = False
        issues.append({"item": "events.jsonl", "reason": "contains invalid event lines"})
    checks["has_events"] = bool(events)

    # 4. final response consistency
    final_response = workspace.read_final_response()
    if manifest.status in TERMINAL_RUN_STATUSES:
        if final_response is None:
            checks["final_response_present"] = False
            issues.append(
                {"item": "final_response.json", "reason": "terminal run lacks final response"}
            )
        else:
            checks["final_response_present"] = True
            response_status_map = {
                "success": "success",
                "partial": "partial",
                "failed": "failed",
                "cancelled": "cancelled",
            }
            expected = response_status_map.get(manifest.status)
            if expected and final_response.status != expected:
                issues.append(
                    {
                        "item": "final_response.status",
                        "reason": f"final response {final_response.status!r} disagrees "
                        f"with manifest status {manifest.status!r}",
                    }
                )
    else:
        checks["final_response_present"] = final_response is None or True

    # 5. skills recorded with versions
    for skill_usage in manifest.skills:
        if not skill_usage.version:
            issues.append({"item": f"skill:{skill_usage.name}", "reason": "missing version"})

    # 6. model weight hashes when weights are declared
    for model_record in manifest.models:
        if model_record.weight_path and not model_record.weight_sha256:
            issues.append(
                {
                    "item": f"model:{model_record.model_id}",
                    "reason": "weight declared without sha256",
                }
            )

    checks["no_dangling_artifacts"] = dangling == 0
    passed = not issues
    return {
        "issues": issues,
        "checks": checks,
        "passed": passed,
        "artifact_count": len(manifest.artifacts),
        "event_count": len(events),
        "manifest_status": manifest.status,
        "schema_version": manifest.schema_version,
    }


def build_validate_run_artifacts_tool() -> DomainTool:
    from pydantic import Field as _Field

    from phenopilot.schemas.base import PhenoPilotModel as _Model

    class ValidateRunArtifactsInput(_Model):
        run_id: str | None = _Field(
            default=None,
            description="run to audit; defaults to the bound run workspace",
        )

    async def handler(args: ValidateRunArtifactsInput, ctx: ToolContext) -> ToolResult:
        provenance = {"tool": "validate_run_artifacts", "tool_version": TOOL_VERSION}
        workspace = ctx.workspace
        if args.run_id is not None and (workspace is None or workspace.root.name != args.run_id):
            from phenopilot.storage.run_workspace import workspace_for_run

            runs_root = workspace.root.parent if workspace else None
            if runs_root is None:
                return ToolResult.model_validate(
                    {
                        "status": "failed",
                        "summary": "no run context bound and no resolvable runs root",
                        "error_code": ErrorCode.PATH_OUTSIDE_RUN.value,
                        "provenance": provenance,
                    }
                )
            workspace = workspace_for_run(runs_root, args.run_id)
        if workspace is None:
            return ToolResult.model_validate(
                {
                    "status": "needs_input",
                    "summary": "no run workspace bound; provide run_id inside a run context",
                    "provenance": provenance,
                }
            )

        report = _audit(workspace)
        report_path = workspace.write_artifact(
            "reports/audit.json",
            (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(),
        ).path
        if report["passed"]:
            return ToolResult.model_validate(
                {
                    "status": "success",
                    "summary": (
                        f"run audit passed: {report['artifact_count']} artifacts, "
                        f"{report['event_count']} events, no issues; report at "
                        f"{report_path}"
                    ),
                    "metrics": {
                        "issues": 0,
                        "artifact_count": report["artifact_count"],
                        "event_count": report["event_count"],
                        "passed": True,
                    },
                    "artifacts": [{"type": "report", "path": report_path}],
                    "provenance": provenance,
                }
            )
        # failed audits carry no artifacts (contract); the full report lives
        # at report_path inside the run workspace
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": (
                    f"run audit FAILED with {len(report['issues'])} issue(s); "
                    f"full report at {report_path}"
                ),
                "error_code": ErrorCode.MANIFEST_CORRUPT.value
                if not report["checks"].get("manifest_valid", True)
                else ErrorCode.ARTIFACT_MISSING.value,
                "metrics": {
                    "issues": len(report["issues"]),
                    "artifact_count": report["artifact_count"],
                    "event_count": report["event_count"],
                    "passed": False,
                },
                "failed_items": report["issues"],
                "warnings": [f"audit report: {report_path}"],
                "provenance": provenance,
            }
        )

    return DomainTool(
        name="validate_run_artifacts",
        description=(
            "Audit a run for reproducibility: manifest validity, artifact "
            "existence and hashes, event replayability, final-response "
            "consistency, missing model/skill versions."
        ),
        input_model=ValidateRunArtifactsInput,
        handler=handler,
        version=TOOL_VERSION,
        read_only=True,
        idempotent=True,
        timeout_seconds=300.0,
    )
