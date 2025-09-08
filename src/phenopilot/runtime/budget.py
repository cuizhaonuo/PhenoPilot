"""Budget tracking and enforcement (PP-012; PRD FR-15, 8.1, 8.2).

Four budget dimensions: turns, cost (USD), wall-clock time, subtasks.
Hitting any limit stops new actions and produces a structured terminal state
(``budget_exceeded`` on the manifest, ``partial`` in the final response) with
a stable error code.
"""

from __future__ import annotations

from datetime import UTC, datetime

from phenopilot.schemas.budget import BudgetDecision, BudgetPolicy, BudgetUsage, TerminationReason
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError

#: Ordered check list: (usage field, policy field, error code, reason label).
_BUDGET_CHECKS: tuple[tuple[str, str, ErrorCode, str], ...] = (
    ("turns_used", "max_turns", ErrorCode.BUDGET_TURNS_EXCEEDED, "turns"),
    ("cost_usd", "max_budget_usd", ErrorCode.BUDGET_COST_EXCEEDED, "cost"),
    ("wall_clock_seconds", "max_wall_clock_seconds", ErrorCode.BUDGET_TIME_EXCEEDED, "time"),
    ("subtasks_used", "max_subtasks", ErrorCode.BUDGET_TASKS_EXCEEDED, "subtasks"),
)


class BudgetTracker:
    """Mutable consumption tracker evaluated against a fixed policy."""

    def __init__(self, policy: BudgetPolicy | None = None) -> None:
        self.policy = policy or BudgetPolicy()
        self.usage = BudgetUsage()
        self.started_at = datetime.now(UTC)

    # ------------------------------------------------------------------ #
    def record_turns(self, turns: int) -> None:
        self.usage = self.usage.model_copy(update={"turns_used": self.usage.turns_used + turns})

    def record_cost(self, cost_usd: float) -> None:
        self.usage = self.usage.model_copy(
            update={"cost_usd": round(self.usage.cost_usd + cost_usd, 6)}
        )

    def record_subtask(self) -> None:
        self.usage = self.usage.model_copy(update={"subtasks_used": self.usage.subtasks_used + 1})

    def record_elapsed(self) -> None:
        elapsed = (datetime.now(UTC) - self.started_at).total_seconds()
        self.usage = self.usage.model_copy(update={"wall_clock_seconds": elapsed})

    # ------------------------------------------------------------------ #
    def check(self) -> BudgetDecision:
        """Evaluate current usage; does not raise."""
        limits_hit: list[str] = []
        code: ErrorCode | None = None
        for usage_field, policy_field, error_code, label in _BUDGET_CHECKS:
            limit = getattr(self.policy, policy_field)
            if limit is None:
                continue
            used = getattr(self.usage, usage_field)
            if used >= limit:
                limits_hit.append(label)
                if code is None:
                    code = error_code
        return BudgetDecision(
            exceeded=bool(limits_hit),
            termination_reason=_termination_reason(code),
            limits_hit=limits_hit,
        )

    def assert_within(self) -> BudgetDecision:
        """Raise a stable budget error when any limit is exhausted."""
        decision = self.check()
        if decision.exceeded and decision.termination_reason:
            code = _code_for_reason(decision.termination_reason)
            raise PhenoPilotError(
                code,
                f"budget exhausted: {', '.join(decision.limits_hit)}",
                {"usage": self.usage.model_dump(), "decision": decision.model_dump()},
            )
        return decision


_REASONS: dict[ErrorCode, TerminationReason] = {
    ErrorCode.BUDGET_TURNS_EXCEEDED: "budget_turns",
    ErrorCode.BUDGET_COST_EXCEEDED: "budget_cost",
    ErrorCode.BUDGET_TIME_EXCEEDED: "budget_time",
    ErrorCode.BUDGET_TASKS_EXCEEDED: "budget_tasks",
}


def _termination_reason(code: ErrorCode | None) -> TerminationReason | None:
    return _REASONS.get(code) if code is not None else None


def _code_for_reason(reason: str) -> ErrorCode:
    return {
        "budget_turns": ErrorCode.BUDGET_TURNS_EXCEEDED,
        "budget_cost": ErrorCode.BUDGET_COST_EXCEEDED,
        "budget_time": ErrorCode.BUDGET_TIME_EXCEEDED,
        "budget_tasks": ErrorCode.BUDGET_TASKS_EXCEEDED,
    }[reason]
