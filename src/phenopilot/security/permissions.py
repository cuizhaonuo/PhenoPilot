"""Permission, approval and sandbox policy (PP-008; PRD 7.1, 16).

Model:

- :class:`PermissionPolicy` makes pure allow/ask/deny decisions from a tool
  name + input (hard deny beats approval, PRD 7.1 s03).
- :class:`PermissionGate` adapts the policy to the SDK ``can_use_tool``
  callback, invokes the human approval handler for ``ask`` decisions, and
  records every decision as an :class:`ApprovalRecord` + audit event.
- :func:`assert_sandbox_ready` implements the fail-closed rule: when the
  sandbox cannot start, high-risk work must be refused (PRD 9.1).
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from claude_agent_sdk.types import PermissionResult, PermissionResultAllow, PermissionResultDeny

from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.security.redaction import redact_dict
from phenopilot.tools.base import ToolContext

Decision = Literal["allow", "ask", "deny"]

ApprovalHandler = Callable[["ApprovalRequest"], Awaitable[bool]]

#: Read-only built-ins that never need approval (PRD 10.3 default tool scope).
READONLY_BUILTIN_TOOLS = frozenset(
    {"Read", "Glob", "Grep", "TodoWrite", "TaskCreate", "TaskUpdate", "TaskGet", "TaskList"}
)

#: Read-only PhenoPilot domain tools (mirrors .claude/settings.json allow list).
READONLY_DOMAIN_TOOLS = frozenset(
    {
        "inspect_dataset",
        "list_vision_models",
        "validate_model_compatibility",
        "compute_phenotypic_traits",
        "merge_metadata",
        "validate_run_artifacts",
        "phenopilot_ping",
    }
)

#: High-risk domain tools requiring explicit approval (PRD 16.2).
HIGH_RISK_DOMAIN_TOOLS: dict[str, str] = {
    "run_vision_inference": "batch visual inference consumes compute and writes predictions",
    "run_statistical_analysis": "statistical model execution affects downstream conclusions",
    "train_vision_model": "long-running training consumes significant resources",
    "register_vision_model": "model registration changes the shared model registry",
    "export_reusable_workflow": "workflow export creates reusable project assets",
}

#: Network-capable built-ins; network is denied by default (PRD 16.1).
NETWORK_BUILTIN_TOOLS = frozenset({"WebSearch", "WebFetch", "WebSearch*"})

#: Bash commands that are hard-denied regardless of any approval (PRD 16.1).
BASH_DENY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("privilege_escalation", re.compile(r"(?:^|[\s;&|])sudo(?:\s|$)")),
    ("system_shutdown", re.compile(r"(?:^|[\s;&|])(?:shutdown|reboot|poweroff|halt)\b")),
    ("disk_format", re.compile(r"\bmkfs(?:\.\w+)?\b|\bdd\s+[^\n]*of=/dev/")),
    (
        "workspace_recursive_delete",
        re.compile(
            r"\brm\s+(?:-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r)[^\n]*"
            r"\s+(?:/|~|\$HOME|\.\./)"
        ),
    ),
    ("dangerous_chmod", re.compile(r"\bchmod\s+(?:777|666)\b")),
    (
        "network_client",
        re.compile(r"(?:^|[\s;&|])(?:curl|wget|nc|ncat|netcat|ssh|scp|sftp|ftp|telnet)\b"),
    ),
    ("env_dumping", re.compile(r"(?:^|[\s;&|])(?:env|printenv)(?:\s|$)")),
    ("env_file_write", re.compile(r"(?:^|[\s;&|]).*>\s*\.?\.?/?\.env")),
)

BASH_READONLY_ALLOWLIST: tuple[re.Pattern[str], ...] = (
    re.compile(r"^git\s+(?:status|diff|log)(?:\s|$)"),
    re.compile(r"^python\s+--version$"),
    re.compile(r"^\s*ls\b"),
)


@dataclass(frozen=True)
class ApprovalRequest:
    """Everything the user needs to decide (PRD 13.1 / 16.2)."""

    tool: str
    action: str
    reason: str
    detail: str
    input_summary: dict[str, Any] = field(default_factory=dict)

    def render(self) -> str:
        return (
            f"approval required: {self.action}\n"
            f"tool: {self.tool}\n"
            f"why: {self.reason}\n"
            f"impact: {self.detail}"
        )


class PermissionPolicy:
    """Pure allow/ask/deny decisions; no I/O, fully unit-testable."""

    def __init__(
        self,
        *,
        run_root: str | None = None,
        data_root: str | None = None,
        external_servers: list[Any] | None = None,
    ) -> None:
        self.run_root = run_root
        self.data_root = data_root
        self.external_servers = external_servers or []

    def decide(self, tool_name: str, tool_input: dict[str, Any]) -> tuple[Decision, str]:
        """Return (decision, reason) for one prospective tool call."""
        # 1. hard denies first: they cannot be overridden by approval (PRD s03)
        if tool_name == "Bash":
            command = str(tool_input.get("command", ""))
            for label, pattern in BASH_DENY_PATTERNS:
                if pattern.search(command):
                    return "deny", f"bash command denied by policy: {label}"
        if tool_name in NETWORK_BUILTIN_TOOLS:
            return "deny", "network tools are disabled by default; use approved MCP tools"

        # external MCP namespaces: allowlist decides, approval still required
        # (PRD 16.2: external calls are high risk)
        external_server = _external_server_name(tool_name)
        if external_server is not None:
            from phenopilot.tools.external import external_tool_allowed

            if not external_tool_allowed(
                external_server, _external_tool(tool_name), self.external_servers
            ):
                return (
                    "deny",
                    f"tool is not on the allow list of external server {external_server!r}",
                )
            return "ask", "external MCP calls require approval and audit"

        # raw research data content may only be read into the model context
        # after informed consent (PRD 16.1)
        if tool_name == "Read" and self.data_root:
            path = str(tool_input.get("file_path", ""))
            if path and _is_inside(path, self.data_root):
                return "ask", "reading raw research data requires informed consent"

        # 2. read-only tools are auto-allowed (PRD 16.1)
        if tool_name in READONLY_BUILTIN_TOOLS:
            return "allow", "read-only builtin tool"
        domain = _domain_tool_name(tool_name)
        if domain and domain in READONLY_DOMAIN_TOOLS:
            return "allow", "read-only domain tool"

        # 3. file writes are restricted to the run workspace (PRD 16.1)
        if tool_name in {"Write", "Edit", "NotebookEdit"}:
            path = str(tool_input.get("file_path", ""))
            if self.run_root and path and _is_inside(path, self.run_root):
                return "allow", "write confined to the run workspace"
            return "deny", "file writes outside the run workspace are not permitted"

        # 4. high-risk actions need explicit human approval (PRD 16.2)
        if domain and domain in HIGH_RISK_DOMAIN_TOOLS:
            return "ask", HIGH_RISK_DOMAIN_TOOLS[domain]
        if tool_name == "Bash":
            return "ask", "bash execution requires approval unless sandboxed and allowlisted"

        # 5. everything else is ask by default (least privilege)
        return "ask", "tool is not on the read-only allowlist"


def _external_server_name(tool_name: str) -> str | None:
    parts = tool_name.split("__")
    if len(parts) == 3 and parts[0] == "mcp" and parts[1] != "phenopilot":
        return parts[1]
    return None


def _external_tool(tool_name: str) -> str:
    parts = tool_name.split("__")
    return parts[2] if len(parts) == 3 else ""


def _domain_tool_name(tool_name: str) -> str | None:
    """Extract the tool name from ``mcp__phenopilot__<tool>`` namespacing."""
    prefix = "mcp__phenopilot__"
    if tool_name.startswith(prefix):
        return tool_name[len(prefix) :]
    return None


def _is_inside(path: str, root: str) -> bool:
    import os
    from pathlib import Path

    resolved = Path(os.path.realpath(path))
    root_resolved = Path(os.path.realpath(root))
    try:
        resolved.relative_to(root_resolved)
        return True
    except ValueError:
        return False


class PermissionGate:
    """SDK ``can_use_tool`` adapter with approval + audit trail.

    Decisions are recorded to the run workspace manifest (approvals section)
    and the events stream. In unattended mode (no approval handler) every
    ``ask`` decision is denied: unattended runs never self-approve (PP-007).
    """

    def __init__(
        self,
        policy: PermissionPolicy | None = None,
        *,
        approval_handler: ApprovalHandler | None = None,
        unattended: bool = False,
    ) -> None:
        self.policy = policy or PermissionPolicy()
        self.approval_handler = approval_handler
        self.unattended = unattended

    def callback(self) -> Callable[[str, dict[str, Any], Any], Awaitable[PermissionResult]]:
        async def can_use_tool(
            tool_name: str, tool_input: dict[str, Any], context: Any
        ) -> PermissionResult:
            return await self.check(tool_name, tool_input)

        return can_use_tool

    async def check(self, tool_name: str, tool_input: dict[str, Any]) -> PermissionResult:
        decision, reason = self.policy.decide(tool_name, tool_input)
        if decision == "allow":
            self._record(tool_name, "approved", f"auto-allowed: {reason}", requested=False)
            return PermissionResultAllow()

        if decision == "deny":
            self._record(tool_name, "denied", f"hard denied: {reason}", requested=False)
            return PermissionResultDeny(message=f"[{ErrorCode.PERMISSION_DENIED.value}] {reason}")

        # ask
        request = ApprovalRequest(
            tool=tool_name,
            action=_action_for(tool_name),
            reason=reason,
            detail=_detail_for(tool_name, tool_input),
            input_summary=redact_dict(tool_input),
        )
        if self.unattended or self.approval_handler is None:
            self._record(tool_name, "denied", "unattended run cannot approve", requested=True)
            return PermissionResultDeny(
                message=(
                    f"[{ErrorCode.PERMISSION_DENIED.value}] {request.render()} "
                    "(no human available; run stopped safely)"
                )
            )

        approved = False
        try:
            approved = await self.approval_handler(request)
        except Exception as exc:  # approval handler failure denies (fail closed)
            approved = False
            reason = f"approval handler error: {type(exc).__name__}"
        if approved:
            self._record(tool_name, "approved", reason, requested=True)
            return PermissionResultAllow()
        self._record(tool_name, "denied", reason, requested=True)
        return PermissionResultDeny(
            message=f"[{ErrorCode.PERMISSION_DENIED.value}] user declined: {reason}"
        )

    def _record(self, tool: str, decision: str, reason: str, *, requested: bool) -> None:
        """Best-effort audit trail; never raises into the SDK loop."""
        ctx = ToolContext.current()
        if ctx.workspace is None:
            return
        try:
            from datetime import UTC, datetime

            record = {
                "action": _action_for(tool),
                "decision": decision,
                "decided_at": datetime.now(UTC).isoformat(),
                "requested_by": "agent",
                "decided_by": "user" if requested else "policy",
                "reason": reason,
            }
            from phenopilot.schemas.artifacts import ApprovalRecord

            def mutate(manifest: Any) -> Any:
                return manifest.model_copy(
                    update={
                        "approvals": [
                            *manifest.approvals,
                            ApprovalRecord.model_validate(record),
                        ]
                    }
                )

            ctx.workspace.update_manifest(mutate)
            ctx.workspace.events.append(
                "approval_decision",
                {"tool": tool, "decision": decision, "reason": reason},
            )
        except Exception:
            pass


def _action_for(tool_name: str) -> str:
    domain = _domain_tool_name(tool_name)
    return f"invoke domain tool {domain}" if domain else f"invoke {tool_name}"


def _detail_for(tool_name: str, tool_input: dict[str, Any]) -> str:
    if tool_name == "Bash":
        return f"command: {tool_input.get('command', '')!r}"
    if tool_name in {"Write", "Edit"}:
        return f"target: {tool_input.get('file_path', '')!r}"
    summary = repr(redact_dict(tool_input))
    return summary[:500]


def assert_sandbox_ready(
    *,
    sandbox_enabled: bool,
    fail_closed: bool,
    platform: str,
    sandbox_available: bool,
) -> None:
    """Fail closed when the sandbox cannot start (PRD 9.1).

    Raises:
        PhenoPilotError: ``SANDBOX_UNAVAILABLE`` when the sandbox is required
            but unavailable and ``fail_closed`` is set.
    """
    if not sandbox_enabled or sandbox_available:
        return
    if fail_closed:
        raise PhenoPilotError(
            ErrorCode.SANDBOX_UNAVAILABLE,
            "sandbox is required but unavailable on this platform; high-risk "
            "tasks must fail closed instead of running unsandboxed",
            {"platform": platform},
        )
