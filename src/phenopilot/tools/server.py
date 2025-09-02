"""In-process MCP server wiring (PP-005).

All PhenoPilot domain tools are served through one namespaced SDK MCP server
(``mcp__phenopilot__<tool>``) created with ``create_sdk_mcp_server``. Tool
discovery, schema validation and result shaping stay identical whether the
caller is the coordinator, a subagent, or an audit harness.
"""

from __future__ import annotations

from typing import Any

from claude_agent_sdk import create_sdk_mcp_server

from phenopilot.tools.base import TOOL_SERVER_NAME, TOOL_SERVER_VERSION, DomainTool


def create_phenopilot_mcp_server(
    tools: list[DomainTool],
) -> dict[str, Any]:
    """Build the in-process MCP server config for the given domain tools.

    Returns the ``McpSdkServerConfig`` dict ready for
    ``ClaudeAgentOptions.mcp_servers={"phenopilot": server}``.
    """
    names = [t.name for t in tools]
    if len(names) != len(set(names)):
        duplicates = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"duplicate tool names: {duplicates}")
    sdk_tools = [t.sdk_tool for t in tools]
    server = create_sdk_mcp_server(
        TOOL_SERVER_NAME,
        version=TOOL_SERVER_VERSION,
        tools=sdk_tools,
    )
    return {TOOL_SERVER_NAME: server}
