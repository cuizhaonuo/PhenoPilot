"""Runners: the two SDK-native entry points (PP-006, PP-007).

- :class:`InteractiveRunner` — multi-turn conversations on a single
  ``ClaudeSDKClient`` connection (streaming consumption, interrupt, clarify).
- :class:`BatchRunner` — one-shot runs through ``query()`` for batch and
  (future) scheduled execution; unattended mode uses ``dontAsk`` so
  approval-requiring actions stop safely instead of being approved.

Both share configuration, schemas, workspace, permissions and budget policy
through :class:`RunnerBase` and the shared terminal mapping; neither runs its
own agent loop — the SDK owns the loop, we consume the typed message stream.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from claude_agent_sdk import ClaudeSDKClient
from claude_agent_sdk.types import (
    AssistantMessage,
    Message,
    ResultMessage,
    SystemMessage,
)

from phenopilot.config import RuntimeConfig
from phenopilot.runtime.options import build_claude_options
from phenopilot.runtime.terminal import map_result_to_final, usage_from_result
from phenopilot.schemas.budget import BudgetUsage
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.schemas.final_response import FinalResponse
from phenopilot.schemas.run_manifest import TERMINAL_RUN_STATUSES, RunManifest
from phenopilot.storage import RunWorkspace, new_run_id
from phenopilot.storage.run_workspace import workspace_for_run
from phenopilot.storage.session_map import ResumeTarget, SessionMapStore
from phenopilot.tools import set_tool_run_context

DEFAULT_RUNS_ROOT = Path("runs")


@runtime_checkable
class ClientProtocol(Protocol):
    """Structural subset of ``ClaudeSDKClient`` used by the runners."""

    async def connect(self) -> None: ...

    def query(self, prompt: str, session_id: str = "default") -> Any: ...

    def receive_messages(self) -> AsyncIterator[Message]: ...

    async def interrupt(self) -> None: ...

    async def rewind_files(self, user_message_id: str) -> None: ...

    async def disconnect(self) -> None: ...


ClientFactory = Callable[[Any], ClientProtocol]
MessageSink = Callable[[Message], None]


@dataclass
class RunResult:
    """Outcome of one runner-driven run (one prompt for batch, N for chat)."""

    response: FinalResponse
    workspace: RunWorkspace
    usage: BudgetUsage = field(default_factory=BudgetUsage)
    turn_summaries: list[str] = field(default_factory=list)


class RunnerBase:
    """Shared wiring: workspace creation, options assembly, finalization."""

    def __init__(
        self,
        config: RuntimeConfig,
        *,
        tools: Sequence[Any] = (),
        agents: dict[str, Any] | None = None,
        hooks: dict[str, list[Any]] | None = None,
        can_use_tool: Any | None = None,
        client_factory: ClientFactory | None = None,
        query_factory: Callable[..., Any] | None = None,
        runs_root: Path | None = None,
        session_store: SessionMapStore | None = None,
    ) -> None:
        self.config = config
        self.tools = list(tools)
        self.agents = agents
        self.hooks = hooks
        self.can_use_tool = can_use_tool
        self._client_factory = client_factory
        self._query_factory = query_factory
        self.runs_root = runs_root or config.runs_root
        self.session_store = session_store

    # ------------------------------------------------------------------ #
    def start_run(
        self,
        goal: str,
        *,
        run_id: str | None = None,
        parent_run_id: str | None = None,
    ) -> RunWorkspace:
        """Create a fresh run workspace and bind the domain tool context."""
        run_id = run_id or new_run_id()
        workspace = RunWorkspace.create(
            self.runs_root, run_id, goal=goal, parent_run_id=parent_run_id
        )
        set_tool_run_context(workspace, run_id)
        return workspace

    def build_options(self, **overrides: Any) -> Any:
        from phenopilot.tools import create_phenopilot_mcp_server

        mcp_servers = create_phenopilot_mcp_server(self.tools) if self.tools else None
        return build_claude_options(
            self.config,
            mcp_servers=mcp_servers,
            hooks=self.hooks,
            can_use_tool=self.can_use_tool,
            agents=self.agents,
            **overrides,
        )

    # ------------------------------------------------------------------ #
    def _finalize(
        self,
        workspace: RunWorkspace,
        response: FinalResponse,
        usage: BudgetUsage,
        *,
        termination_hint: str | None = None,
    ) -> FinalResponse:
        """Persist the final response, close the manifest and audit it.

        The manifest is updated in a single locked mutation so the terminal
        status, finished_at, usage and failure records stay consistent.
        """
        response = response.model_copy(update={"run_id": workspace.root.name})
        termination = termination_hint or _reason_from_status(response.status)
        status = _manifest_status(response.status)

        def mutate(manifest: RunManifest) -> RunManifest:
            update: dict[str, Any] = {
                "status": status,
                "session_id": response.session_id or manifest.session_id,
                "usage": usage,
                "failed_items": [*manifest.failed_items, *response.failed_items],
                "termination_reason": termination,
            }
            if status in TERMINAL_RUN_STATUSES:
                update["finished_at"] = manifest.finished_at or datetime.now(UTC)
            return manifest.model_copy(update=update)

        workspace.update_manifest(mutate)
        workspace.write_final_response(response)
        self._mark_store_status(workspace.root.name, response.status)
        workspace.events.append(
            "run_finished",
            {"status": response.status, "termination_reason": termination},
        )
        set_tool_run_context(None, None)
        return response

    def _record_session(self, workspace: RunWorkspace, session_id: str | None) -> None:
        """Persist run_id ↔ session_id mapping as soon as the SDK reports it."""
        if not session_id:
            return
        workspace.update_manifest(
            lambda m: (
                m if m.session_id == session_id else m.model_copy(update={"session_id": session_id})
            )
        )
        if self.session_store is not None:
            run_id = workspace.root.name
            existing = self.session_store.get_for_run(run_id)
            if existing is None or existing.session_id != session_id:
                self.session_store.set_run_session(
                    run_id,
                    session_id,
                    status="running",
                    permission_mode=self.config.permission_mode,
                )

    def _mark_store_status(self, run_id: str, status: str) -> None:
        if self.session_store is not None:
            entry = self.session_store.get_for_run(run_id)
            if entry is not None:
                self.session_store.set_run_session(
                    run_id,
                    entry.session_id,
                    status=status,
                    permission_mode=entry.permission_mode,
                    user=entry.user,
                    parent_run_id=entry.parent_run_id,
                    forked=entry.forked,
                )


def _reason_from_status(status: str) -> str:
    return {
        "success": "completed",
        "partial": "completed",
        "failed": "error",
        "cancelled": "cancelled",
        "needs_input": "completed",
        "needs_approval": "completed",
    }.get(status, "completed")


def _manifest_status(status: str) -> str:
    """Map FinalResponse statuses onto RunManifest statuses."""
    return {
        "success": "success",
        "partial": "partial",
        "failed": "failed",
        "cancelled": "cancelled",
        "needs_input": "running",  # run continues after user provides input
        "needs_approval": "running",
    }.get(status, "running")


class InteractiveRunner(RunnerBase):
    """Multi-turn entry point on one persistent ``ClaudeSDKClient``."""

    def __init__(self, config: RuntimeConfig, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self._client: ClientProtocol | None = None
        self._interrupted = False
        self._usage = BudgetUsage()
        self._workspace: RunWorkspace | None = None

    async def start(
        self,
        goal: str,
        *,
        run_id: str | None = None,
        recovery: ResumeTarget | None = None,
    ) -> RunWorkspace:
        """Create the run workspace and connect the SDK client.

        Pass a validated :class:`ResumeTarget` (from
        :class:`SessionRecoveryService`) to resume or fork a persisted session;
        otherwise a fresh run workspace is created.
        """
        if self._client is not None:
            raise PhenoPilotError(
                ErrorCode.SESSION_MISMATCH,
                "interactive runner already started; use a new runner per run",
                {},
            )
        if recovery is not None:
            self._workspace = workspace_for_run(self.runs_root, recovery.run_id)
            set_tool_run_context(self._workspace, recovery.run_id)
            options = self.build_options(
                resume=recovery.session_id,
                fork_session=recovery.fork_session,
                cwd=Path.cwd(),
            )
        else:
            self._workspace = self.start_run(goal, run_id=run_id)
            options = self.build_options(cwd=Path.cwd())
        self._client = self._make_client(options)
        await self._client.connect()
        self._workspace.events.append("session_connected", {})
        return self._workspace

    def _make_client(self, options: Any) -> ClientProtocol:
        if self._client_factory is not None:
            return self._client_factory(options)
        return ClaudeSDKClient(options)

    @property
    def workspace(self) -> RunWorkspace:
        if self._workspace is None:
            raise PhenoPilotError(ErrorCode.SESSION_NOT_FOUND, "runner not started", {})
        return self._workspace

    async def send(self, prompt: str, *, on_message: MessageSink | None = None) -> FinalResponse:
        """Send one user turn and consume the stream to its terminal message."""
        if self._client is None:
            raise PhenoPilotError(ErrorCode.SESSION_NOT_FOUND, "call start() before send()", {})
        self.workspace.events.append("user_prompt_submitted", {"chars": len(prompt)})
        await self._client.query(prompt)

        final: ResultMessage | None = None
        async for message in self._client.receive_messages():
            if on_message is not None:
                on_message(message)
            if isinstance(message, AssistantMessage):
                pass  # streaming text handled by caller/UI layer
            elif isinstance(message, SystemMessage):
                self._record_session(self.workspace, message.data.get("session_id"))
            elif isinstance(message, ResultMessage):
                final = message
                self._usage = BudgetUsage.model_validate(
                    {
                        "turns_used": self._usage.turns_used + message.num_turns,
                        "cost_usd": self._usage.cost_usd + (message.total_cost_usd or 0.0),
                        "wall_clock_seconds": self._usage.wall_clock_seconds
                        + message.duration_ms / 1000.0,
                        "subtasks_used": self._usage.subtasks_used,
                    }
                )
                self._record_session(self.workspace, message.session_id)

        if final is None:
            raise PhenoPilotError(
                ErrorCode.TOOL_INTERNAL_ERROR,
                "message stream ended without a terminal result message",
                {},
            )
        response = map_result_to_final(final, run_id=self.workspace.root.name)
        return self._finalize(self.workspace, response, self._usage)

    async def interrupt(self) -> None:
        """Interrupt the current SDK turn; artifacts already written stay."""
        if self._client is not None and not self._interrupted:
            self._interrupted = True
            await self._client.interrupt()
            self.workspace.events.append("run_interrupted", {})

    async def rewind_files(self, user_message_id: str) -> None:
        """Rewind file changes to the checkpoint before one user message.

        SDK file checkpointing only covers Write/Edit changes made in the
        session; research inputs stay read-only and run artifacts live in the
        workspace, so a rewind can never delete domain results or inputs
        (PRD FR-15A).
        """
        if self._client is None:
            raise PhenoPilotError(ErrorCode.SESSION_NOT_FOUND, "runner not started", {})
        await self._client.rewind_files(user_message_id)
        self.workspace.events.append("files_rewound", {"user_message_id": user_message_id})

    async def close(self) -> None:
        if self._client is not None:
            await self._client.disconnect()
            self._client = None


class BatchRunner(RunnerBase):
    """One-shot entry point through ``query()`` (batch / future cron)."""

    def __init__(self, config: RuntimeConfig, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)

    async def run(
        self,
        prompt: str,
        *,
        goal: str | None = None,
        run_id: str | None = None,
        unattended: bool = True,
        recovery: ResumeTarget | None = None,
    ) -> RunResult:
        """Execute one prompt to completion; safe for unattended contexts.

        With ``unattended=True`` the permission mode is forced to ``dontAsk``:
        actions that would require approval are denied by the SDK and the run
        ends as ``needs_approval`` instead of being approved automatically
        (PRD 12.5). A validated ``recovery`` target resumes/forks a persisted
        session instead of starting a fresh run.
        """
        overrides: dict[str, Any] = {}
        if unattended:
            overrides["permission_mode_override"] = "dontAsk"
        if recovery is not None:
            workspace = workspace_for_run(self.runs_root, recovery.run_id)
            set_tool_run_context(workspace, recovery.run_id)
            overrides["resume"] = recovery.session_id
            overrides["fork_session"] = recovery.fork_session
        else:
            workspace = self.start_run(goal or prompt[:200], run_id=run_id)
        options = self.build_options(**overrides)

        query_factory = self._query_factory or _default_query
        usage = BudgetUsage()
        final: ResultMessage | None = None

        async for message in query_factory(prompt, options=options):
            if isinstance(message, SystemMessage):
                self._record_session(workspace, message.data.get("session_id"))
            elif isinstance(message, ResultMessage):
                final = message
                usage = usage_from_result(message)

        if final is None:
            raise PhenoPilotError(
                ErrorCode.TOOL_INTERNAL_ERROR,
                "query stream ended without a terminal result message",
                {},
            )
        response = map_result_to_final(final, run_id=workspace.root.name)
        response = self._finalize(workspace, response, usage)
        return RunResult(response=response, workspace=workspace, usage=usage)


async def _default_query(prompt: str, *, options: Any) -> AsyncIterator[Message]:
    from claude_agent_sdk import query as sdk_query

    async for message in sdk_query(prompt=prompt, options=options):
        yield message


def default_client_factory(options: Any) -> ClientProtocol:
    """Default interactive client factory (overridable for tests)."""
    return ClaudeSDKClient(options)


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}
