"""External MCP server support (PP-303; PRD FR-14, 5.5, 14, 19.1).

External servers are opt-in through an explicit allowlist file. Rules:

- unknown servers are rejected before any connection (stable error);
- server names are normalized (``^[a-z][a-z0-9_-]{0,31}$``) and namespaced
  ``mcp__<server>__<tool>`` in permission decisions;
- tool calls into external namespaces require approval per PRD 16.2 and are
  audited; tools outside a server's allow list are hard-denied;
- connection problems fail closed for external tools only and never affect
  local domain tools.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from phenopilot.schemas.errors import ErrorCode, PhenoPilotError

SERVER_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


class ExternalServerConfig(BaseModel):
    """One allowed external MCP server."""

    model_config = ConfigDict(extra="forbid")

    name: str
    transport: str = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    url: str | None = None
    allowed_tools: list[str] | str = "*"
    timeout_seconds: float = Field(default=30.0, gt=0)

    @model_validator(mode="after")
    def _check(self) -> ExternalServerConfig:
        if not SERVER_NAME_PATTERN.match(self.name):
            raise ValueError(f"server name {self.name!r} must match {SERVER_NAME_PATTERN.pattern}")
        if self.transport == "stdio" and not self.command:
            raise ValueError("stdio servers need a command")
        if self.transport in {"sse", "http"} and not self.url:
            raise ValueError(f"{self.transport} servers need a url")
        if self.transport not in {"stdio", "sse", "http"}:
            raise ValueError(f"unknown transport: {self.transport!r}")
        return self


def load_external_servers(config_path: Path) -> list[ExternalServerConfig]:
    """Load and validate the external allowlist; unknown fields fail fast."""
    if not config_path.is_file():
        return []
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PhenoPilotError(
            ErrorCode.CONFIG_INVALID_JSON,
            f"external MCP config is not valid JSON: {exc.msg}",
            {"path": str(config_path)},
        ) from exc
    if not isinstance(raw, dict) or set(raw) - {"servers"}:
        raise PhenoPilotError(
            ErrorCode.CONFIG_INVALID_FIELD,
            'external MCP config must be {"servers": [...]}',
            {"path": str(config_path)},
        )
    servers: list[ExternalServerConfig] = []
    names: set[str] = set()
    for index, entry in enumerate(raw.get("servers", [])):
        try:
            server = ExternalServerConfig.model_validate(entry)
        except ValidationError as exc:
            raise PhenoPilotError(
                ErrorCode.CONFIG_INVALID_FIELD,
                f"invalid external server entry at index {index}",
                {"path": str(config_path), "errors": exc.errors(include_url=False)},
            ) from exc
        if server.name in names:
            raise PhenoPilotError(
                ErrorCode.CONFIG_INVALID_FIELD,
                f"duplicate external server name: {server.name!r}",
                {"path": str(config_path)},
            )
        names.add(server.name)
        servers.append(server)
    return servers


def is_external_tool(tool_name: str) -> str | None:
    """Return the server name for ``mcp__<server>__<tool>`` style names."""
    parts = tool_name.split("__")
    if len(parts) == 3 and parts[0] == "mcp" and parts[1] != "phenopilot":
        return parts[1]
    return None


def external_tool_allowed(server: str, tool: str, servers: list[ExternalServerConfig]) -> bool:
    """True when the tool is on the server's allow list."""
    for config in servers:
        if config.name != server:
            continue
        if config.allowed_tools == "*":
            return True
        return tool in config.allowed_tools
    return False


def to_sdk_mcp_servers(servers: list[ExternalServerConfig]) -> dict[str, dict[str, Any]]:
    """Render allowlisted servers as SDK ``mcp_servers`` entries."""
    rendered: dict[str, dict[str, Any]] = {}
    for server in servers:
        if server.transport == "stdio":
            rendered[server.name] = {
                "type": "stdio",
                "command": server.command,
                "args": list(server.args),
            }
        else:
            rendered[server.name] = {"type": server.transport, "url": server.url}
    return rendered


async def check_server_health(
    server: ExternalServerConfig,
    probe: Callable[[ExternalServerConfig], Awaitable[list[str]]] | None = None,
) -> list[str]:
    """Discover tools from an external server via an injectable probe.

    The default probe (no stdio plumbing in tests) fails closed: external
    servers must be reachable through an explicitly configured probe or the
    SDK's own connection handling.
    """
    if probe is None:
        raise PhenoPilotError(
            ErrorCode.SANDBOX_UNAVAILABLE,
            f"external server {server.name!r} is not reachable: no connection "
            "probe configured (fail closed)",
            {"server": server.name},
        )
    return await probe(server)
