"""Meta tools: liveness and environment introspection (PP-005 examples).

``phenopilot_ping`` is the canonical DomainTool example: read-only, idempotent,
strict input schema, and it exercises the full contract path (validation ->
handler -> ToolResult -> provenance).
"""

from __future__ import annotations

import platform
import sys

import claude_agent_sdk

from phenopilot import __version__
from phenopilot.schemas.base import PhenoPilotModel
from phenopilot.schemas.tool_result import ToolResult
from phenopilot.tools.base import DomainTool, ToolContext


class PingInput(PhenoPilotModel):
    """Input for ``phenopilot_ping``."""

    echo: str | None = None


async def _ping_handler(args: PingInput, ctx: ToolContext) -> ToolResult:
    return ToolResult.model_validate(
        {
            "status": "success",
            "summary": "phenopilot domain tools are available",
            "metrics": {
                "phenopilot_version": __version__,
                "sdk_version": claude_agent_sdk.__version__,
                "python_version": platform.python_version(),
                "platform": sys.platform,
            },
            "provenance": {"tool": "phenopilot_ping", "tool_version": "1.0.0"},
        }
    )


def build_ping_tool() -> DomainTool:
    return DomainTool(
        name="phenopilot_ping",
        description="Liveness check for the PhenoPilot domain MCP server.",
        input_model=PingInput,
        handler=_ping_handler,
        read_only=True,
        idempotent=True,
        timeout_seconds=5.0,
    )
