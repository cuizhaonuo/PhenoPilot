"""Bounded retry for provably idempotent operations (PP-012; PRD 17.1).

Rules:

- only idempotent operations may be retried automatically;
- permission denials and invalid inputs are never retried;
- retries are bounded with a small deterministic backoff.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

from phenopilot.schemas.errors import ErrorCode, PhenoPilotError

T = TypeVar("T")

#: Error codes that a retry could plausibly fix (transient conditions).
RETRYABLE_CODES: frozenset[ErrorCode] = frozenset(
    {
        ErrorCode.TOOL_TIMEOUT,
        ErrorCode.TOOL_INTERNAL_ERROR,
        ErrorCode.SANDBOX_UNAVAILABLE,  # e.g. transient sandbox setup races
    }
)

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 0.25


def is_retryable_error(exc: Exception) -> bool:
    """True when a bounded retry might plausibly succeed."""
    if isinstance(exc, PhenoPilotError):
        return exc.code in RETRYABLE_CODES
    # SDK/transport-level timeouts surface as TimeoutError
    return isinstance(exc, (TimeoutError, ConnectionError))


async def retry_idempotent(
    operation: Callable[[], Awaitable[T]],
    *,
    is_idempotent: bool = True,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    should_retry: Callable[[Exception], bool] = is_retryable_error,
) -> T:
    """Run ``operation`` with bounded retries for idempotent work only.

    Non-idempotent operations are executed exactly once: any exception
    propagates immediately, so a retry can never duplicate a side effect.
    """
    if not is_idempotent:
        return await operation()

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await operation()
        except Exception as exc:
            if not should_retry(exc) or attempt == max_attempts:
                raise
            last_error = exc
            await asyncio.sleep(backoff_seconds * attempt)
    raise (
        last_error if last_error is not None else RuntimeError("retry loop exited without result")
    )  # pragma: no cover - unreachable
