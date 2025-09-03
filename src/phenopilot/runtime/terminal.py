"""Terminal-state mapping from SDK ``ResultMessage`` to ``FinalResponse``.

Both runners (interactive and batch) share this mapping so identical task
outcomes produce identical terminal states regardless of entry point (PP-006
acceptance; PRD 13.2).

Structured output is trusted only after schema validation: a validation
failure must never mark a run as successful (PRD FR-02).
"""

from __future__ import annotations

from typing import Any

from claude_agent_sdk.types import ResultMessage
from pydantic import ValidationError

from phenopilot.schemas.budget import BudgetUsage
from phenopilot.schemas.errors import ErrorCode
from phenopilot.schemas.final_response import FinalResponse

#: SDK result subtypes that correspond to exhausted budgets (PRD 17.1).
_BUDGET_SUBTYPES: dict[str, ErrorCode] = {
    "error_max_turns": ErrorCode.BUDGET_TURNS_EXCEEDED,
    "error_max_budget_usd": ErrorCode.BUDGET_COST_EXCEEDED,
}

_ABORTED_REASONS = {"aborted_streaming", "aborted_tools"}


def usage_from_result(result: ResultMessage) -> BudgetUsage:
    """Extract token/turn/cost usage as reported by the SDK."""
    usage = result.usage or {}
    return BudgetUsage.model_validate(
        {
            "turns_used": result.num_turns,
            "cost_usd": result.total_cost_usd or 0.0,
            "wall_clock_seconds": result.duration_ms / 1000.0,
            "subtasks_used": usage.get("subtasks", 0) or 0,
        }
    )


def map_result_to_final(
    result: ResultMessage,
    *,
    run_id: str,
    accumulated_usage: BudgetUsage | None = None,
) -> FinalResponse:
    """Map the SDK terminal message to a schema-valid FinalResponse."""
    # 1. structured output wins when it validates (trust but verify)
    structured: Any = result.structured_output
    if structured is not None:
        payload = dict(structured) if isinstance(structured, dict) else {"summary": str(structured)}
        payload.setdefault("run_id", run_id)
        payload["run_id"] = run_id
        try:
            response = FinalResponse.model_validate(payload)
        except ValidationError:
            return FinalResponse.model_validate(
                {
                    "status": "failed",
                    "summary": (
                        "structured output failed schema validation; the run "
                        "cannot be marked successful"
                    ),
                    "run_id": run_id,
                    "error_code": ErrorCode.SCHEMA_VALIDATION_FAILED.value,
                    "limitations": ["the agent's structured output was not schema-valid"],
                }
            )
        return _with_session(response, result)

    # 2. synthesize a contract-valid response from SDK terminal fields
    base: dict[str, Any] = {
        "summary": (result.result or "run finished without a summary").strip()[:8000],
        "run_id": run_id,
        "session_id": result.session_id,
    }

    if result.is_error or result.errors:
        error_code = _BUDGET_SUBTYPES.get(result.subtype or "", ErrorCode.TOOL_INTERNAL_ERROR)
        base.update(
            {
                "status": "partial" if result.subtype in _BUDGET_SUBTYPES else "failed",
                "error_code": error_code.value,
                "failed_items": [
                    {
                        "item": "remaining_planned_work",
                        "reason": "the run ended before completing all planned work",
                        "error_code": error_code.value,
                    }
                ],
                "limitations": [*(result.errors or [])],
                "recommended_next_actions": ["resume the session to continue the run"],
            }
        )
        return FinalResponse.model_validate(base)

    if (result.terminal_reason or "") in _ABORTED_REASONS or result.stop_reason == "interrupted":
        base.update(
            {
                "status": "cancelled",
                "failed_items": [
                    {
                        "item": "remaining_planned_work",
                        "reason": "run was cancelled before completion",
                    }
                ],
                "limitations": ["run was cancelled before completion"],
                "recommended_next_actions": ["resume the session to continue the run"],
            }
        )
        return FinalResponse.model_validate(base)

    if result.permission_denials:
        base.update(
            {
                "status": "needs_approval",
                "summary": "the run paused: actions require user approval",
                "recommended_next_actions": [
                    "review and approve the requested actions, then resume",
                ],
            }
        )
        return FinalResponse.model_validate(base)

    base["status"] = "success"
    return FinalResponse.model_validate(base)


def _with_session(response: FinalResponse, result: ResultMessage) -> FinalResponse:
    """Ensure the session id from the SDK terminal message is recorded."""
    if response.session_id == result.session_id or not result.session_id:
        return response
    return response.model_copy(update={"session_id": result.session_id})
