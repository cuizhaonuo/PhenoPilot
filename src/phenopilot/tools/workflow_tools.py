"""``export_reusable_workflow`` — parameterized Skill export (PP-207; PRD FR-20).

A workflow is a parameterized, versioned recipe derived from a successful
run: explicit inputs, ordered tool steps with placeholder arguments, and the
approval points. Sanitization rules (PP-207 security):

- absolute paths and run-specific roots become ``{{inputs.*}}`` placeholders;
- secret-shaped values are redacted before they enter the Skill;
- removing an input is a breaking change: the new version's major must be
  greater than the old one.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import Field

from phenopilot.schemas.base import PHENOPILOT_SCHEMA_VERSION, PhenoPilotModel
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.schemas.tool_result import ToolResult
from phenopilot.security.redaction import redact_text
from phenopilot.tools.base import DomainTool, ToolContext

TOOL_VERSION = "1.0.0"

# A path starts with "/" NOT preceded by a word char, so relative
# references like "reports/gate.json" are left intact.
ABSOLUTE_PATH_PATTERN = re.compile(r"(?P<path>(?<![\w.\-])/(?:[\w.\-]+/)*[\w.\-]+/?)")


class WorkflowStep(PhenoPilotModel):
    tool: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)


class WorkflowDefinition(PhenoPilotModel):
    """Machine-readable parameterized workflow (exportable/reusable)."""

    schema_version: str = PHENOPILOT_SCHEMA_VERSION  # type: ignore[assignment]
    name: str = Field(min_length=1, max_length=64)
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    description: str = Field(min_length=1, max_length=2000)
    inputs: dict[str, str] = Field(default_factory=dict)
    steps: list[WorkflowStep] = Field(min_length=1)
    approvals_required: list[str] = Field(default_factory=list)
    source_run_id: str | None = None


def sanitize_args(args: dict[str, Any], input_names: list[str]) -> dict[str, Any]:
    """Replace absolute paths / secrets with input placeholders or redactions."""
    sanitized: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, str):
            cleaned = redact_text(value)

            def _replace(match: re.Match[str]) -> str:
                path = match.group("path")
                for name in input_names:
                    if name in path:
                        return f"{{{{inputs.{name}}}}}"
                return "[REDACTED_PATH]"

            cleaned = ABSOLUTE_PATH_PATTERN.sub(_replace, cleaned)
            sanitized[key] = cleaned
        else:
            sanitized[key] = value
    return sanitized


def check_version_compatibility(old: WorkflowDefinition, new: WorkflowDefinition) -> None:
    """Removing an input is breaking: it requires a major version bump."""
    removed = set(old.inputs) - set(new.inputs)
    if not removed:
        return
    old_major = int(old.version.split(".")[0])
    new_major = int(new.version.split(".")[0])
    if new_major <= old_major:
        raise PhenoPilotError(
            ErrorCode.SKILL_VERSION_INCOMPATIBLE,
            f"breaking change: inputs removed ({sorted(removed)}); the new "
            f"version {new.version} must bump the major version above "
            f"{old.version}",
            {"removed": sorted(removed), "old": old.version, "new": new.version},
        )


def load_workflow(path: Path) -> WorkflowDefinition:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return WorkflowDefinition.model_validate(raw)


class ExportWorkflowInput(PhenoPilotModel):
    name: str = Field(min_length=1, max_length=64)
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    description: str = Field(min_length=1, max_length=2000)
    inputs: dict[str, str] = Field(default_factory=dict)
    steps: list[WorkflowStep] = Field(min_length=1)
    source_run_id: str | None = None
    skills_root: str = Field(default=".claude/skills", min_length=1)
    write_approved: bool = False


async def _export_handler(args: ExportWorkflowInput, ctx: ToolContext) -> ToolResult:
    provenance = {"tool": "export_reusable_workflow", "tool_version": TOOL_VERSION}

    # every step must reference a known domain tool
    from phenopilot.tools import build_domain_tools

    known = {t.name for t in build_domain_tools()}
    unknown = [s.tool for s in args.steps if s.tool not in known]
    if unknown:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": f"unknown tools in workflow: {unknown}",
                "error_code": ErrorCode.TOOL_NOT_FOUND.value,
                "provenance": provenance,
            }
        )

    sanitized_steps = [
        {"tool": step.tool, "args": sanitize_args(step.args, list(args.inputs))}
        for step in args.steps
    ]
    workflow = WorkflowDefinition.model_validate(
        {
            "schema_version": PHENOPILOT_SCHEMA_VERSION,
            "name": args.name,
            "version": args.version,
            "description": args.description,
            "inputs": args.inputs,
            "steps": sanitized_steps,
            "approvals_required": [],
            "source_run_id": args.source_run_id,
        }
    )

    skills_root = Path(args.skills_root)
    skill_dir = skills_root / args.name
    if not args.write_approved:
        return ToolResult.model_validate(
            {
                "status": "needs_approval",
                "summary": (
                    f"writing project skill files to {skill_dir} changes shared "
                    "project assets and requires explicit approval"
                ),
                "provenance": provenance,
            }
        )
    workflow_json = json.dumps(workflow.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    skill_md = (
        f"---\nname: {args.name}\n"
        f"description: {args.description}\n"
        f"version: {args.version}\n---\n\n"
        f"# {args.name}（可复用 workflow）\n\n"
        "本 Skill 由 `export_reusable_workflow` 从成功 run 导出。\n\n"
        "## 输入\n\n"
        + "\n".join(f"- `{k}`: {v}" for k, v in args.inputs.items())
        + "\n\n## 步骤\n\n"
        + "\n".join(
            f"{i + 1}. `{s['tool']}` 参数: `{json.dumps(s['args'], sort_keys=True)}`"
            for i, s in enumerate(sanitized_steps)
        )
        + "\n\n## 复用约束\n\n"
        "- 复用时必须重新执行数据检查、单位与模型兼容性验证\n"
        "- 禁止无验证重放旧工具参数（PRD 12.5）\n"
    )
    if ctx.workspace is None:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": "workflow export requires a run workspace (skills are "
                "project assets written via the audited export flow)",
                "error_code": ErrorCode.PATH_OUTSIDE_RUN.value,
                "provenance": provenance,
            }
        )
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(skill_md, encoding="utf-8")
    (skill_dir / "workflow.json").write_text(workflow_json, encoding="utf-8")
    ctx.workspace.events.append(
        "workflow_exported",
        {"name": args.name, "version": args.version, "steps": len(sanitized_steps)},
    )
    return ToolResult.model_validate(
        {
            "status": "success",
            "summary": (
                f"workflow {args.name}@{args.version} exported with "
                f"{len(sanitized_steps)} sanitized step(s); skill files written "
                f"to {skill_dir}"
            ),
            "metrics": {"steps": len(sanitized_steps), "inputs": len(args.inputs)},
            "provenance": provenance,
        }
    )


def build_export_reusable_workflow_tool() -> DomainTool:
    return DomainTool(
        name="export_reusable_workflow",
        description=(
            "Export a successful run's tool sequence as a parameterized, "
            "versioned workflow Skill with sanitized arguments; reuses must "
            "re-validate data, units and model compatibility."
        ),
        input_model=ExportWorkflowInput,
        handler=_export_handler,
        version=TOOL_VERSION,
        read_only=False,
        idempotent=True,
    )
