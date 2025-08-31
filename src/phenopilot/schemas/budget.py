"""Budget contracts (PP-003, PP-012; PRD FR-15)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from phenopilot.schemas.base import PhenoPilotModel

TerminationReason = Literal[
    "completed",
    "cancelled",
    "budget_turns",
    "budget_cost",
    "budget_time",
    "budget_tasks",
    "max_turns",
    "error",
    "aborted_streaming",
    "aborted_tools",
]


class BudgetPolicy(PhenoPilotModel):
    """Declared limits for a run or subtask; ``None`` means "no explicit cap"
    for that dimension (global defaults still apply at runtime)."""

    max_turns: int | None = Field(default=None, ge=1)
    max_budget_usd: float | None = Field(default=None, gt=0)
    max_wall_clock_seconds: float | None = Field(default=None, gt=0)
    max_subtasks: int | None = Field(default=None, ge=1)


class BudgetUsage(PhenoPilotModel):
    """Observed consumption snapshot."""

    turns_used: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)
    wall_clock_seconds: float = Field(default=0.0, ge=0)
    subtasks_used: int = Field(default=0, ge=0)


class BudgetDecision(PhenoPilotModel):
    """Outcome of evaluating usage against policy."""

    exceeded: bool
    termination_reason: TerminationReason | None = None
    limits_hit: list[str] = Field(default_factory=list)
