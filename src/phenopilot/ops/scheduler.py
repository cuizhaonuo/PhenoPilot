"""Standard-library scheduler for scheduled runs (PP-302; PRD FR-19, 5.7, 17.3).

A thin cron-like layer on asyncio + `zoneinfo`:

- 5-field cron expressions (minute hour day-of-month month day-of-week)
  with ``*``, ``*/n``, lists and ranges;
- durable schedule records (file lock + atomic replace), one-shot times;
- the same schedule cannot fire twice in the same minute;
- missed-run policies on restart: ``skip`` or ``run_once``;
- the scheduler NEVER executes agent work itself: it only invokes the
  injected executor (which routes through the batch ``query()`` entry) and
  never bypasses permissions or budgets.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.storage.atomic import atomic_write_json

SCHEDULES_FILENAME = "schedules.json"


# --------------------------------------------------------------------- #
# cron expression matching
# --------------------------------------------------------------------- #
def _parse_field(field: str, low: int, high: int) -> set[int]:
    """Parse one cron field into a set of matching values."""
    values: set[int] = set()
    for part in field.split(","):
        if "/" in part:
            base, step_str = part.split("/", 1)
            step = int(step_str)
            if step <= 0:
                raise PhenoPilotError(
                    ErrorCode.SCHEDULE_INVALID, f"cron step must be >= 1: {part!r}", {}
                )
            if base == "*":
                start, end = low, high
            elif "-" in base:
                start_s, end_s = base.split("-", 1)
                start, end = int(start_s), int(end_s)
            else:
                start, end = int(base), high
            values.update(range(start, end + 1, step))
        elif "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            if start > end or start < low or end > high:
                raise PhenoPilotError(
                    ErrorCode.SCHEDULE_INVALID, f"cron range invalid: {part!r}", {}
                )
            values.update(range(start, end + 1))
        elif part == "*":
            values.update(range(low, high + 1))
        else:
            try:
                value = int(part)
            except ValueError as exc:
                raise PhenoPilotError(
                    ErrorCode.SCHEDULE_INVALID,
                    f"cron field is not numeric: {part!r}",
                    {},
                ) from exc
            if value < low or value > high:
                raise PhenoPilotError(
                    ErrorCode.SCHEDULE_INVALID,
                    f"cron value {value} out of range [{low}, {high}]",
                    {},
                )
            values.add(value)
    return values


class CronSpec:
    """Parsed, validated 5-field cron expression."""

    def __init__(self, expression: str) -> None:
        parts = expression.split()
        if len(parts) != 5:
            raise PhenoPilotError(
                ErrorCode.SCHEDULE_INVALID,
                f"cron expression must have 5 fields, got {len(parts)}: {expression!r}",
                {"expression": expression},
            )
        self.expression = expression
        self.minutes = _parse_field(parts[0], 0, 59)
        self.hours = _parse_field(parts[1], 0, 23)
        self.days_of_month = _parse_field(parts[2], 1, 31)
        self.months = _parse_field(parts[3], 1, 12)
        self.days_of_week = _parse_field(parts[4], 0, 6)

    def matches(self, moment: datetime) -> bool:
        # cron day-of-week: 0=Sunday..6=Saturday; Python weekday(): Monday=0
        cron_dow = (moment.weekday() + 1) % 7
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and moment.day in self.days_of_month
            and moment.month in self.months
            and cron_dow in self.days_of_week
        )

    def next_fire_after(self, moment: datetime) -> datetime:
        """Next matching minute strictly after ``moment`` (same timezone)."""
        candidate = moment.replace(second=0, microsecond=0) + timedelta(minutes=1)
        for _ in range(366 * 24 * 60):  # search bound: one year of minutes
            if self.matches(candidate):
                return candidate
            candidate += timedelta(minutes=1)
        raise PhenoPilotError(
            ErrorCode.SCHEDULE_INVALID,
            "cron expression never fires within one year",
            {"expression": self.expression},
        )


# --------------------------------------------------------------------- #
# durable schedule records
# --------------------------------------------------------------------- #
class MissedRunPolicy(StrEnum):
    SKIP = "skip"
    RUN_ONCE = "run_once"


class ScheduleRecord(BaseModel):
    """One durable schedule entry."""

    model_config = ConfigDict(extra="forbid")

    schedule_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    prompt: str = Field(min_length=1)
    cron: str | None = None
    one_shot_at: datetime | None = None
    timezone: str = "UTC"
    missed_run_policy: MissedRunPolicy = MissedRunPolicy.SKIP
    max_runs: int | None = None
    runs_executed: int = 0
    status: str = "active"  # active | cancelled | expired
    last_fired_minute: datetime | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ScheduleStore:
    """Locked, atomically-replaced schedule index."""

    def __init__(self, schedules_root: Path) -> None:
        self.path = schedules_root / SCHEDULES_FILENAME

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise PhenoPilotError(
                ErrorCode.MANIFEST_CORRUPT, "schedule index corrupt", {"path": str(self.path)}
            )
        return raw

    def save(self, record: ScheduleRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        index = self._load()
        index[record.schedule_id] = record.model_dump(mode="json")
        lock_path = self.path.with_suffix(".lock")
        with open(lock_path, "a+b") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                atomic_write_json(self.path, index)
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def get(self, schedule_id: str) -> ScheduleRecord:
        raw = self._load().get(schedule_id)
        if raw is None:
            raise PhenoPilotError(
                ErrorCode.ARTIFACT_MISSING,
                f"unknown schedule: {schedule_id}",
                {"schedule_id": schedule_id},
            )
        return ScheduleRecord.model_validate(raw)

    def list(self) -> list[ScheduleRecord]:
        return [ScheduleRecord.model_validate(raw) for raw in self._load().values()]

    def all(self) -> dict[str, dict[str, Any]]:
        return self._load()


# --------------------------------------------------------------------- #
# scheduler loop
# --------------------------------------------------------------------- #
Executor = Callable[[ScheduleRecord, datetime], Awaitable[Any]]


class Scheduler:
    """Async scheduler loop; deterministic under an injected clock."""

    def __init__(
        self,
        store: ScheduleStore,
        executor: Executor,
        *,
        interval_seconds: float = 1.0,
    ) -> None:
        self.store = store
        self.executor = executor
        self.interval = interval_seconds
        self._task: asyncio.Task[Any] | None = None
        self._stopped = asyncio.Event()

    def add_schedule(
        self,
        *,
        prompt: str,
        cron: str | None = None,
        one_shot_at: datetime | None = None,
        timezone: str = "UTC",
        missed_run_policy: MissedRunPolicy = MissedRunPolicy.SKIP,
        max_runs: int | None = None,
    ) -> ScheduleRecord:
        if (cron is None) == (one_shot_at is None):
            raise PhenoPilotError(
                ErrorCode.SCHEDULE_INVALID,
                "exactly one of cron / one_shot_at must be provided",
                {},
            )
        if cron is not None:
            CronSpec(cron)  # validation
        record = ScheduleRecord(
            prompt=prompt,
            cron=cron,
            one_shot_at=one_shot_at,
            timezone=timezone,
            missed_run_policy=missed_run_policy,
            max_runs=max_runs,
        )
        self.store.save(record)
        return record

    def cancel_schedule(self, schedule_id: str) -> ScheduleRecord:
        record = self.store.get(schedule_id)
        record.status = "cancelled"
        self.store.save(record)
        return record

    def _fire_due(
        self, now_by_tz: Callable[[str], datetime]
    ) -> list[tuple[ScheduleRecord, datetime]]:
        fired: list[tuple[ScheduleRecord, datetime]] = []
        for record in self.store.list():
            if record.status != "active":
                continue
            if record.max_runs is not None and record.runs_executed >= record.max_runs:
                record.status = "expired"
                self.store.save(record)
                continue
            tz = ZoneInfo(record.timezone)
            now = now_by_tz(record.timezone)
            current_minute = now.replace(second=0, microsecond=0)
            due_minute: datetime | None = None
            if record.cron is not None:
                spec = CronSpec(record.cron)
                last = record.last_fired_minute
                # find the most recent matching minute since last fire
                candidate = current_minute
                for _ in range(60 * 24 * 2):
                    if spec.matches(candidate) and (last is None or candidate > last):
                        due_minute = candidate
                        break
                    if last is not None and candidate <= last:
                        break
                    candidate -= timedelta(minutes=1)
            elif record.one_shot_at is not None:
                one_shot = record.one_shot_at.astimezone(tz).replace(second=0, microsecond=0)
                if record.last_fired_minute is not None:
                    # already fired once; one-shots never repeat
                    record.status = "expired"
                    self.store.save(record)
                    continue
                if one_shot == current_minute:
                    due_minute = one_shot
                elif one_shot < current_minute:
                    # missed while the process was down: apply policy
                    if record.missed_run_policy is MissedRunPolicy.SKIP:
                        record.status = "expired"
                        self.store.save(record)
                        continue
                    record.missed_run_policy = MissedRunPolicy.SKIP  # fire once only
                    due_minute = one_shot

            if due_minute is None:
                continue
            # same-minute dedupe
            if record.last_fired_minute == due_minute:
                continue
            record.last_fired_minute = due_minute
            record.runs_executed += 1
            if record.max_runs is not None and record.runs_executed >= record.max_runs:
                record.status = "expired"
            self.store.save(record)
            fired.append((record, due_minute))
        return fired

    async def tick(self, now_by_tz: Callable[[str], datetime]) -> list[Any]:
        """One scheduler pass: fire all due schedules via the executor."""
        fired = self._fire_due(now_by_tz)
        outcomes: list[Any] = []
        for record, due_minute in fired:
            outcomes.append(await self.executor(record, due_minute))
        return outcomes

    async def run_forever(self, clock: Callable[[], datetime] | None = None) -> None:
        """Loop until stopped; ``clock`` injects a deterministic clock."""
        while not self._stopped.is_set():
            try:
                if clock is not None:
                    await self.tick(lambda _tz: clock())
                else:
                    await self.tick(lambda tz: datetime.now(ZoneInfo(tz)))
            except PhenoPilotError:
                pass  # invalid schedules must not kill the loop
            try:
                await asyncio.wait_for(self._stopped.wait(), timeout=self.interval)
            except TimeoutError:
                continue

    def start(self, clock: Callable[[], datetime] | None = None) -> None:
        self._stopped.clear()
        self._task = asyncio.get_running_loop().create_task(self.run_forever(clock))

    async def stop(self) -> None:
        self._stopped.set()
        if self._task is not None:
            with __import__("contextlib").suppress(asyncio.CancelledError):
                await self._task
