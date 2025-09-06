"""Lifecycle hooks and audit events (PP-009; PRD FR-09, 7.3, 9.2).

Every audited SDK hook writes a redacted :class:`RunEvent` line into the run's
``events.jsonl``. Hook guarantees:

- fast, deterministic, dependency-free bodies;
- every tool call yields a paired PostToolUse or PostToolUseFailure event;
- a failing audit hook must never broaden permissions: PreToolUse failures
  deny the call (fail closed), others swallow and log (PRD 16.3).
"""

from __future__ import annotations

import logging
from typing import Any, cast

from claude_agent_sdk.types import HookEvent, HookMatcher

from phenopilot.schemas.errors import PhenoPilotError
from phenopilot.security.redaction import contains_secret, redact_dict
from phenopilot.storage import RunWorkspace

logger = logging.getLogger("phenopilot.audit")

AUDITED_HOOK_EVENTS: tuple[str, ...] = (
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "PostToolUseFailure",
    "PreCompact",
    "SubagentStop",
    "Stop",
)


class AuditHooks:
    """Builds the SDK hook callback set bound to one run workspace."""

    def __init__(self, workspace: RunWorkspace, *, session_id: str | None = None) -> None:
        self.workspace = workspace
        self.session_id = session_id

    # ------------------------------------------------------------------ #
    def _record(self, event_type: str, data: dict[str, Any], **fields: Any) -> None:
        """Append a redacted event; audit failures are logged, never raised."""
        try:
            self.workspace.events.append(event_type, redact_dict(data), **fields)
        except Exception:
            logger.exception("audit event %s could not be recorded", event_type)

    # ------------------------------------------------------------------ #
    async def on_user_prompt_submit(
        self, hook_input: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        prompt = str(hook_input.get("prompt", ""))
        self._record("user_prompt", {"chars": len(prompt), "preview": prompt[:120]})
        if contains_secret(prompt):
            # block the prompt from reaching the model (PRD 16.3)
            return {
                "decision": "block",
                "reason": ("prompt appears to contain a credential; remove secrets and resubmit"),
            }
        return {}

    async def on_pre_tool_use(
        self, hook_input: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        try:
            tool_name = str(hook_input.get("tool_name", ""))
            tool_input = hook_input.get("tool_input", {}) or {}
            self._record(
                "tool_call_started",
                {
                    "tool": tool_name,
                    "tool_use_id": tool_use_id,
                    "input_summary": redact_dict(tool_input),
                },
            )
            return {}
        except PhenoPilotError:
            raise
        except Exception:  # fail closed: never let audit failure widen access
            logger.exception("PreToolUse audit hook failed")
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": "audit hook failure; failing closed",
                }
            }

    async def on_post_tool_use(
        self, hook_input: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        try:
            self._record(
                "tool_call_finished",
                {
                    "tool": hook_input.get("tool_name"),
                    "tool_use_id": tool_use_id,
                    "output_summary": _output_summary(hook_input.get("tool_response")),
                },
            )
        except Exception:
            logger.exception("PostToolUse audit event failed")
        return {}

    async def on_post_tool_use_failure(
        self, hook_input: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        error = str(hook_input.get("error", ""))
        self._record(
            "tool_call_failed",
            {
                "tool": hook_input.get("tool_name"),
                "tool_use_id": tool_use_id,
                "error_preview": error[:200],
                "is_interrupt": bool(hook_input.get("is_interrupt", False)),
            },
        )
        return {}

    async def on_pre_compact(
        self, hook_input: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        """Archive the run state boundary before context compaction (PRD 14.2)."""
        try:
            manifest = self.workspace.read_manifest()
            snapshot = {
                "trigger": hook_input.get("trigger"),
                "run_id": manifest.run_id,
                "status": manifest.status,
                "artifact_count": len(manifest.artifacts),
                "failed_items": len(manifest.failed_items),
                "session_id": manifest.session_id,
            }
        except Exception:
            snapshot = {"trigger": hook_input.get("trigger"), "manifest": "unavailable"}
        self._record("pre_compact_boundary", snapshot)
        return {}

    async def on_subagent_stop(
        self, hook_input: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        self._record(
            "subagent_stopped",
            {
                "agent_id": hook_input.get("agent_id"),
                "agent_type": hook_input.get("agent_type"),
            },
        )
        return {}

    async def on_stop(
        self, hook_input: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        try:
            manifest = self.workspace.read_manifest()
            self._record(
                "run_stop",
                {
                    "status": manifest.status,
                    "artifacts": len(manifest.artifacts),
                    "incomplete": manifest.status == "running",
                },
            )
        except Exception:
            self._record("run_stop", {"manifest": "unavailable"})
        return {}

    # ------------------------------------------------------------------ #
    def to_sdk_hooks(self) -> dict[HookEvent, list[HookMatcher]]:
        def matcher(callback: Any) -> HookMatcher:
            return HookMatcher(hooks=[cast(Any, callback)])

        return {
            "UserPromptSubmit": [matcher(self.on_user_prompt_submit)],
            "PreToolUse": [matcher(self.on_pre_tool_use)],
            "PostToolUse": [matcher(self.on_post_tool_use)],
            "PostToolUseFailure": [matcher(self.on_post_tool_use_failure)],
            "PreCompact": [matcher(self.on_pre_compact)],
            "SubagentStop": [matcher(self.on_subagent_stop)],
            "Stop": [matcher(self.on_stop)],
        }


def build_audit_hooks(
    workspace: RunWorkspace, *, session_id: str | None = None
) -> dict[HookEvent, list[HookMatcher]]:
    """Register the PhenoPilot audit hook set on an SDK options hooks dict."""
    return AuditHooks(workspace, session_id=session_id).to_sdk_hooks()


def _output_summary(tool_response: Any) -> str:
    """Short redacted summary of a tool response for the audit trail."""
    if tool_response is None:
        return ""
    if isinstance(tool_response, str):
        return _clip(tool_response)
    if isinstance(tool_response, dict):
        content = tool_response.get("content")
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict) and first.get("type") == "text":
                text = str(first.get("text", ""))
                try:
                    from phenopilot.schemas.tool_result import ToolResult

                    parsed = ToolResult.model_validate_json(text)
                    return f"status={parsed.status} artifacts={len(parsed.artifacts)}"
                except Exception:
                    return _clip(text)
        return _clip(str(redact_dict(tool_response)))
    return _clip(str(tool_response))


def _clip(text: str, limit: int = 200) -> str:
    return text[:limit]
