"""PhenoPilot agents: registry, coordinator, routing and skills."""

from __future__ import annotations

from phenopilot.agents.registry import (
    AGENT_SPECS,
    ALL_SUBAGENT_NAMES,
    COORDINATOR_NAME,
    COORDINATOR_TOOLS,
    build_agents,
    build_coordinator_definition,
)
from phenopilot.agents.routing import RouteDecision, route
from phenopilot.agents.skills import SkillRegistry, expected_skill_names

__all__ = [
    "AGENT_SPECS",
    "ALL_SUBAGENT_NAMES",
    "COORDINATOR_NAME",
    "COORDINATOR_TOOLS",
    "RouteDecision",
    "SkillRegistry",
    "build_agents",
    "build_coordinator_definition",
    "expected_skill_names",
    "route",
]
