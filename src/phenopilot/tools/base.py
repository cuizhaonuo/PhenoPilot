"""Domain tool infrastructure (PP-005).

Every PhenoPilot domain tool is exposed through the SDK's in-process MCP
(``@tool`` + ``create_sdk_mcp_server``). The :class:`DomainTool` wrapper adds
the shared contract layer on top:

- strict Pydantic input validation *before* any domain logic runs;
- a universal :class:`~phenopilot.schemas.ToolResult` response envelope;
- bounded execution (timeout) and predictable error classification;
- idempotency keys so retries are provably safe (PRD 17.1);
- large results are spilled to the run workspace: tool results only ever
  carry summaries and artifact references.
"""

from __future__ import annotations

import asyncio
import os
import traceback
import uuid
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from phenopilot.schemas.artifacts import ToolProvenance
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.schemas.tool_result import ToolResult

if TYPE_CHECKING:
    from phenopilot.storage.run_workspace import RunWorkspace

TOOL_SERVER_NAME = "phenopilot"
TOOL_SERVER_VERSION = "1.0.0"

#: Tool results above this size get their metrics truncated; the full data
#: belongs in artifacts, not in model context (PRD 11.1).
MAX_RESULT_CHARS = 20_000

_current_workspace: ContextVar[RunWorkspace | None] = ContextVar(
    "phenopilot_current_workspace", default=None
)
_current_run_id: ContextVar[str | None] = ContextVar("phenopilot_current_run_id", default=None)


def set_tool_run_context(workspace: RunWorkspace | None, run_id: str | None) -> None:
    """Bind the active run to the current async context (set once per run)."""
    _current_workspace.set(workspace)
    _current_run_id.set(run_id)


@dataclass
class ToolContext:
    """Execution context handed to every domain tool handler."""

    run_id: str | None = None
    invocation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    idempotency_key: str | None = None
    workspace: RunWorkspace | None = None

    @classmethod
    def current(cls, *, idempotency_key: str | None = None) -> ToolContext:
        """Build a context from the ambient run context (set by the runtime)."""
        return cls(
            run_id=_current_run_id.get(),
            idempotency_key=idempotency_key,
            workspace=_current_workspace.get(),
        )

    def write_artifact(self, relative_path: str, data: bytes) -> str:
        """Persist an artifact into the current run and return its path.

        Raises a stable error when no run context is bound: tools must never
        write outside a run workspace.
        """
        if self.workspace is None:
            raise PhenoPilotError(
                ErrorCode.PATH_OUTSIDE_RUN,
                "no run workspace bound; artifacts can only be written inside the active run",
                {"tool_artifact": relative_path},
            )
        artifact = self.workspace.write_artifact(relative_path, data)
        return artifact.path


ToolHandler = Callable[[Any, ToolContext], Awaitable[ToolResult]]


class DomainTool:
    """Wraps one domain capability with the PhenoPilot tool contract."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        input_model: type[Any],
        handler: ToolHandler,
        version: str = "1.0.0",
        read_only: bool = False,
        destructive: bool = False,
        idempotent: bool = False,
        timeout_seconds: float = 120.0,
    ) -> None:
        if not name.replace("_", "").isalnum():
            raise ValueError(f"tool name must be snake_case: {name!r}")
        self.name = name
        self.description = description
        self.input_model = input_model
        self.handler = handler
        self.version = version
        self.read_only = read_only
        self.destructive = destructive
        self.idempotent = idempotent
        self.timeout_seconds = timeout_seconds
        self._cache: dict[str, ToolResult] = {}
        self._invoked_keys: set[str] = set()

    # ------------------------------------------------------------------ #
    @property
    def json_schema(self) -> dict[str, Any]:
        """Strict JSON Schema for the tool input (additionalProperties=false)."""
        schema: dict[str, Any] = self.input_model.model_json_schema()
        schema.pop("title", None)
        schema["additionalProperties"] = False
        return schema

    def validate_args(self, args: dict[str, Any]) -> Any:
        return self.input_model.model_validate(args)

    # ------------------------------------------------------------------ #
    def _failed(self, ctx: ToolContext, code: ErrorCode, message: str) -> ToolResult:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": message[:4000],
                "error_code": code.value,
                "provenance": self._provenance(ctx),
            }
        )

    def _validation_failed(self, ctx: ToolContext) -> ToolResult:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": "invalid input; domain logic was not executed",
                "error_code": ErrorCode.TOOL_INPUT_INVALID.value,
                "provenance": self._provenance(ctx),
            }
        )

    def _provenance(self, ctx: ToolContext) -> ToolProvenance:
        return ToolProvenance.model_validate(
            {
                "tool": self.name,
                "tool_version": self.version,
                "run_id": ctx.run_id,
                "invocation_id": ctx.invocation_id,
            }
        )

    # ------------------------------------------------------------------ #
    async def execute(self, raw_args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Validate, execute and classify one invocation (never raises)."""
        try:
            args = self.validate_args(raw_args)
        except ValidationError:
            return self._validation_failed(ctx)

        if ctx.idempotency_key is not None:
            cached = self._cache.get(ctx.idempotency_key)
            if cached is not None:
                # idempotent tool: replay the cached result (safe retry)
                return cached.model_copy(deep=True)
            if ctx.idempotency_key in self._invoked_keys:
                # non-idempotent tool repeated under the same retry key
                return self._failed(
                    ctx,
                    ErrorCode.TOOL_NOT_IDEMPOTENT,
                    f"tool {self.name} is not idempotent; repeating invocation "
                    "with the same idempotency key is not permitted",
                )
            self._invoked_keys.add(ctx.idempotency_key)

        try:
            result = await asyncio.wait_for(self.handler(args, ctx), timeout=self.timeout_seconds)
        except TimeoutError:
            return self._failed(
                ctx,
                ErrorCode.TOOL_TIMEOUT,
                f"tool {self.name} exceeded {self.timeout_seconds:.0f}s timeout",
            )
        except asyncio.CancelledError:
            raise  # cancellation must propagate to the SDK loop unchanged
        except PhenoPilotError as exc:
            failed = self._failed(ctx, exc.code, exc.message)
            return failed
        except Exception as exc:
            if os.environ.get("PHENOPILOT_TOOL_DEBUG"):
                traceback.print_exc()
            return self._failed(
                ctx,
                ErrorCode.TOOL_INTERNAL_ERROR,
                f"tool {self.name} failed internally: {type(exc).__name__}",
            )

        # normalize provenance + enforce result size discipline
        result = self._normalize(result, ctx)
        if ctx.idempotency_key is not None and self.idempotent:
            self._cache[ctx.idempotency_key] = result
        return result

    def _normalize(self, result: ToolResult, ctx: ToolContext) -> ToolResult:
        provenance = self._provenance(ctx)
        data = result.model_dump()
        data["provenance"] = provenance.model_dump()
        normalized = ToolResult.model_validate(data)
        if len(normalized.model_dump_json()) > MAX_RESULT_CHARS:
            truncated = normalized.model_copy(
                update={
                    "metrics": {"_truncated": True},
                    "warnings": [
                        *normalized.warnings,
                        "result exceeded size limit; metrics truncated - full data is in artifacts",
                    ],
                }
            )
            return truncated
        return normalized

    # ------------------------------------------------------------------ #
    @property
    def sdk_tool(self) -> Any:
        """The ``claude_agent_sdk.tool`` definition registered on the MCP server."""
        from claude_agent_sdk import tool as sdk_tool_decorator
        from mcp.types import ToolAnnotations

        annotations = ToolAnnotations(
            readOnlyHint=self.read_only,
            destructiveHint=self.destructive,
            idempotentHint=self.idempotent,
            openWorldHint=False,
        )
        domain_tool = self

        @sdk_tool_decorator(self.name, self.description, self.json_schema, annotations=annotations)
        async def _invoke(args: dict[str, Any]) -> dict[str, Any]:
            ctx = ToolContext.current()
            result = await domain_tool.execute(dict(args), ctx)
            return result.to_sdk_content()

        return _invoke


def make_domain_tool(
    *,
    name: str,
    description: str,
    input_model: type[Any],
    handler: ToolHandler,
    **kwargs: Any,
) -> DomainTool:
    """Concise constructor used by tool modules and tests."""
    return DomainTool(
        name=name, description=description, input_model=input_model, handler=handler, **kwargs
    )
