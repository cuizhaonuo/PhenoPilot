"""Dependency-aware parallel orchestration (PP-301; PRD FR-18, 10.8).

Only tasks without data dependencies run in parallel; dependent tasks wait
for all their dependencies to succeed. One failed task skips its dependents
(explicitly marked ``skipped``) but never pollutes sibling results. Manifests
stay single-writer: tasks write their own subdirectories and the orchestrator
never writes shared files.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from phenopilot.schemas.errors import ErrorCode, PhenoPilotError


@dataclass
class TaskSpec:
    """One orchestratable task: async work plus its dependencies."""

    task_id: str
    work: Callable[[], Awaitable[Any]]
    depends_on: list[str] = field(default_factory=list)


@dataclass
class TaskResult:
    task_id: str
    status: str  # success | failed | skipped | cancelled
    result: Any = None
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


def _validate_dag(tasks: dict[str, TaskSpec]) -> None:
    """Reject unknown dependencies and cycles before execution."""
    for spec in tasks.values():
        for dep in spec.depends_on:
            if dep not in tasks:
                raise PhenoPilotError(
                    ErrorCode.AGENT_UNKNOWN,
                    f"task {spec.task_id!r} depends on unknown task {dep!r}",
                    {"task": spec.task_id, "dependency": dep},
                )

    # Kahn's algorithm for cycle detection
    indegree = dict.fromkeys(tasks, 0)
    dependents: dict[str, list[str]] = {tid: [] for tid in tasks}
    for tid, spec in tasks.items():
        for dep in spec.depends_on:
            indegree[tid] += 1
            dependents[dep].append(tid)
    ready = [tid for tid, degree in indegree.items() if degree == 0]
    visited = 0
    while ready:
        current = ready.pop()
        visited += 1
        for dependent in dependents[current]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
    if visited != len(tasks):
        raise PhenoPilotError(
            ErrorCode.DELEGATION_INVALID,
            "task graph contains a dependency cycle",
            {"tasks": sorted(tasks)},
        )


async def execute_dag(
    tasks: dict[str, TaskSpec],
    *,
    max_concurrency: int = 2,
) -> dict[str, TaskResult]:
    """Execute the task DAG with bounded parallelism and dep-aware ordering."""
    _validate_dag(tasks)
    results: dict[str, TaskResult] = {}
    semaphore = asyncio.Semaphore(max_concurrency)
    completion: dict[str, asyncio.Event] = {tid: asyncio.Event() for tid in tasks}

    async def run_task(tid: str, spec: TaskSpec) -> None:
        # wait for all dependencies to complete (they must succeed)
        for dep in spec.depends_on:
            await completion[dep].wait()
        dep_failed = any(results[dep].status != "success" for dep in spec.depends_on)
        if dep_failed:
            failed_deps = [d for d in spec.depends_on if results[d].status != "success"]
            results[tid] = TaskResult(
                task_id=tid,
                status="skipped",
                error=f"skipped: dependencies not successful: {failed_deps}",
                finished_at=datetime.now(UTC),
            )
            completion[tid].set()
            return

        async with semaphore:
            results[tid] = TaskResult(task_id=tid, status="failed", started_at=datetime.now(UTC))
            try:
                result = await spec.work()
                results[tid] = TaskResult(
                    task_id=tid,
                    status="success",
                    result=result,
                    started_at=results[tid].started_at,
                    finished_at=datetime.now(UTC),
                )
            except asyncio.CancelledError:
                results[tid] = TaskResult(
                    task_id=tid,
                    status="cancelled",
                    started_at=results[tid].started_at,
                    finished_at=datetime.now(UTC),
                )
                raise
            except Exception as exc:
                results[tid] = TaskResult(
                    task_id=tid,
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                    started_at=results[tid].started_at,
                    finished_at=datetime.now(UTC),
                )
            finally:
                completion[tid].set()

    try:
        await asyncio.gather(*(run_task(tid, spec) for tid, spec in tasks.items()))
    except asyncio.CancelledError:
        # outer cancellation: record anything still pending as cancelled
        for tid, result in results.items():
            if result.status not in {"success", "failed", "skipped", "cancelled"}:
                results[tid] = TaskResult(task_id=tid, status="cancelled")
        raise
    return results
