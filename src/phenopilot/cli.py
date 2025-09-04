"""PhenoPilot CLI — the thin application layer (PP-006/PP-007; PRD 7.3).

Subcommands:

- ``chat``      interactive multi-turn session on one ClaudeSDKClient
- ``run``       one-shot batch execution through ``query()``
- ``resume``    resume (or fork) a persisted session by run id
- ``agents``    list the registered subagents
- ``skills``    list the discovered project skills

The CLI only renders the SDK message stream and collects input; the agent
loop itself belongs entirely to the Claude Agent SDK.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

from claude_agent_sdk.types import (
    AssistantMessage,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ToolUseBlock,
)

from phenopilot.config import load_runtime_config
from phenopilot.schemas.errors import PhenoPilotError
from phenopilot.security.redaction import RedactionFilter


def _find_project_root() -> Path:
    """Walk up from cwd to find the repository root holding .claude/."""
    current = Path.cwd()
    for candidate in (current, *current.parents):
        if (candidate / ".claude" / "settings.json").is_file():
            return candidate
    return current


def _build_config() -> Any:
    return load_runtime_config(_find_project_root())


def _render(message: Any) -> str | None:
    """Human-facing one-line rendering of an SDK stream message."""
    if isinstance(message, AssistantMessage):
        parts = [
            block.text
            for block in message.content
            if isinstance(block, TextBlock) and block.text.strip()
        ]
        if parts:
            joined = "".join(parts)
            return joined
        tool_uses = [b.name for b in message.content if isinstance(b, ToolUseBlock)]
        if tool_uses:
            return f"\n[tool] {', '.join(tool_uses)}"
        return None
    if isinstance(message, SystemMessage):
        if message.subtype == "init":
            session_id = message.data.get("session_id", "")
            return f"[session] {session_id}"
        return None
    if isinstance(message, ResultMessage):
        cost = f"cost=${message.total_cost_usd:.4f}" if message.total_cost_usd else ""
        reason = message.terminal_reason
        return f"\n[turn {message.num_turns}] {cost} terminal={reason}"
    return None


def _print_final(response: Any) -> None:
    print("\n=== final response ===")
    print(f"status: {response.status}")
    print(f"summary: {response.summary}")
    if response.failed_items:
        print("failed items:")
        for item in response.failed_items:
            print(f"  - {item.item}: {item.reason}")
    if response.recommended_next_actions:
        print("next actions:")
        for action in response.recommended_next_actions:
            print(f"  - {action}")
    print(f"run_id: {response.run_id}")


async def _cmd_chat(args: argparse.Namespace) -> int:
    from phenopilot.runtime.runners import InteractiveRunner
    from phenopilot.tools import build_ping_tool

    config = _build_config()
    runner = InteractiveRunner(config, tools=[build_ping_tool()])
    goal = args.goal or "interactive research session"
    workspace = await runner.start(goal)
    print(f"run: {workspace.root.name}  (empty line or Ctrl-D to finish, Ctrl-C to interrupt)")
    while True:
        try:
            prompt = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            await runner.interrupt()
            print("\n[interrupted]")
            break
        if not prompt:
            break
        response = await runner.send(
            prompt, on_message=lambda m: print(_render(m) or "", end="", flush=True)
        )
        _print_final(response)
    await runner.close()
    return 0


async def _cmd_run(args: argparse.Namespace) -> int:
    from phenopilot.runtime.runners import BatchRunner
    from phenopilot.tools import build_ping_tool

    config = _build_config()
    runner = BatchRunner(config, tools=[build_ping_tool()])
    result = await runner.run(args.prompt, unattended=not args.interactive)
    _print_final(result.response)
    return 0 if result.response.status in {"success", "partial"} else 1


async def _cmd_resume(args: argparse.Namespace) -> int:
    from phenopilot.runtime.runners import InteractiveRunner
    from phenopilot.storage.session_map import SessionMapStore, SessionRecoveryService

    config = _build_config()
    runs_root = config.runs_root
    recovery = SessionRecoveryService(runs_root, SessionMapStore(runs_root))
    if args.fork:
        target, _parent = recovery.prepare_fork(args.run_id, goal=args.goal or "forked session")
    else:
        target = recovery.prepare_resume(args.run_id)

    runner = InteractiveRunner(config, session_store=SessionMapStore(runs_root))
    await runner.start(args.goal or "resumed session", recovery=target)
    response = await runner.send(args.prompt or "continue the run")
    _print_final(response)
    await runner.close()
    return 0


def _cmd_agents(_args: argparse.Namespace) -> int:
    from phenopilot.agents.registry import build_agents

    for name, definition in build_agents().items():
        print(f"{name}: {definition.description}")
        tools = ", ".join(definition.tools or [])
        print(f"  tools: {tools}")
    return 0


def _cmd_skills(_args: argparse.Namespace) -> int:
    from phenopilot.agents.skills import SkillRegistry

    for skill in SkillRegistry(_find_project_root()).discover():
        print(f"{skill.name} (v{skill.version}): {skill.description}")
    return 0


def main(argv: list[str] | None = None) -> int:
    import logging

    logging.getLogger().addFilter(RedactionFilter())

    parser = argparse.ArgumentParser(
        prog="phenopilot",
        description="PhenoPilot: conversational plant phenotyping research agent",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    chat = sub.add_parser("chat", help="interactive multi-turn session")
    chat.add_argument("--goal", default=None, help="research goal for the run manifest")

    run = sub.add_parser("run", help="one-shot batch run")
    run.add_argument("prompt", help="the task prompt")
    run.add_argument("--interactive", action="store_true", help="allow approval prompts")

    resume = sub.add_parser("resume", help="resume (or fork) a persisted session")
    resume.add_argument("run_id", help="the run to resume")
    resume.add_argument("--fork", action="store_true", help="fork into a new run")
    resume.add_argument("--goal", default=None)
    resume.add_argument("--prompt", default=None)

    sub.add_parser("agents", help="list registered subagents")
    sub.add_parser("skills", help="list project skills")

    args = parser.parse_args(argv)

    handlers: dict[str, Any] = {
        "chat": _cmd_chat,
        "run": _cmd_run,
        "resume": _cmd_resume,
        "agents": _cmd_agents,
        "skills": _cmd_skills,
    }
    handler = handlers[args.command]
    try:
        result = handler(args)
        if asyncio.iscoroutine(result):
            return int(asyncio.run(result))
        return int(result)
    except PhenoPilotError as exc:
        print(f"error [{exc.code.value}]: {exc.message}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
