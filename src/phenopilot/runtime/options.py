"""Assembly of ``ClaudeAgentOptions`` from PhenoPilot configuration (PP-006).

This is the single place where PhenoPilot policy meets the SDK: setting
sources, system prompt preset, permission mode, sandbox, budgets and hooks.
No other module may construct ``ClaudeAgentOptions`` so that the policy stays
auditable and identical across both entry points.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from claude_agent_sdk import AgentDefinition, ClaudeAgentOptions

from phenopilot.config import RuntimeConfig
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError


def build_claude_options(
    config: RuntimeConfig,
    *,
    mcp_servers: dict[str, Any] | None = None,
    hooks: dict[str, list[Any]] | None = None,
    can_use_tool: Any | None = None,
    agents: dict[str, AgentDefinition] | None = None,
    permission_mode_override: str | None = None,
    resume: str | None = None,
    fork_session: bool = False,
    cwd: Path | None = None,
) -> ClaudeAgentOptions:
    """Build SDK options from the resolved runtime configuration.

    Args:
        config: resolved runtime configuration.
        mcp_servers: in-process/external MCP server configs (e.g. from
            :func:`phenopilot.tools.create_phenopilot_mcp_server`).
        hooks: SDK hook matchers (see PP-009).
        can_use_tool: permission callback (see PP-008).
        agents: subagent definitions (see PP-014).
        permission_mode_override: e.g. ``"dontAsk"`` for unattended runs;
            must not weaken the configured interactive mode.
        resume: session id to resume.
        fork_session: fork instead of continue when resuming.
        cwd: working directory for the session.

    Raises:
        PhenoPilotError: ``CONFIG_UNSAFE_MODE`` when bypass permissions are
            requested without the explicit CI opt-in.
    """
    mode = permission_mode_override or config.permission_mode
    if mode == "bypassPermissions" and not config.allow_bypass_permissions:
        raise PhenoPilotError(
            ErrorCode.CONFIG_UNSAFE_MODE,
            "bypassPermissions requested but not enabled in configuration; "
            "bypass requires the isolated-CI opt-in environment pair",
            {"requested_mode": mode},
        )

    return ClaudeAgentOptions(
        # PRD 7.2: only project settings may influence scientific runs.
        setting_sources=["project"],
        system_prompt={
            "type": "preset",
            "preset": "claude_code",
            "append": config.system_prompt_append,
        },
        model=config.model,
        fallback_model=config.fallback_model,
        max_turns=config.max_turns,
        max_budget_usd=config.max_budget_usd,
        permission_mode=mode,  # type: ignore[arg-type]
        sandbox=cast(Any, config.sandbox.to_sdk_dict()),
        mcp_servers=mcp_servers or {},
        strict_mcp_config=True,
        hooks=cast(Any, hooks),
        can_use_tool=can_use_tool,
        agents=agents,
        resume=resume,
        fork_session=fork_session,
        cwd=cwd,
        enable_file_checkpointing=config.enable_file_checkpointing,
    )
