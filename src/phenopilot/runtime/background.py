"""Background job management (PP-201; PRD FR-17, 9.5, 17.2).

Design constraints (issues PP-201):

- asyncio only; no Celery/Redis/queue frameworks;
- durable state: the job index is a locked, atomically-replaced JSON file;
- each job writes only its own run workspace/job log;
- clients may disconnect: jobs keep running in-process and their state is
  recoverable from the index; a restart marks in-flight jobs ``interrupted``
  (training resumes from checkpoints at the adapter level);
- duplicate submissions are deduplicated by idempotency key;
- cancellation is cooperative: the wrapped coroutine observes
  ``asyncio.CancelledError`` and the manager records a ``cancelled`` state
  with partial logs intact.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.storage.atomic import atomic_write_json

INDEX_FILENAME = "index.json"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"  # in-flight when the process died


class JobRecord(BaseModel):
    """One durable background job record."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    run_id: str
    kind: str
    status: JobStatus = JobStatus.QUEUED
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    idempotency_key: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
    result: dict[str, Any] | None = None


class JobManager:
    """Owns the lifecycle of background jobs for one jobs root."""

    def __init__(self, jobs_root: Path) -> None:
        self.jobs_root = jobs_root
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._tasks: dict[str, asyncio.Task[Any]] = {}

    # ------------------------------------------------------------------ #
    # durable index
    # ------------------------------------------------------------------ #
    @property
    def index_path(self) -> Path:
        return self.jobs_root / INDEX_FILENAME

    def _load_index(self) -> dict[str, dict[str, Any]]:
        if not self.index_path.exists():
            return {}
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise PhenoPilotError(
                ErrorCode.MANIFEST_CORRUPT,
                "job index is corrupt (expected an object)",
                {"path": str(self.index_path)},
            )
        return raw

    def _save_index(self, index: dict[str, dict[str, Any]]) -> None:
        lock_path = self.index_path.with_suffix(".lock")
        with open(lock_path, "a+b") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                atomic_write_json(self.index_path, index)
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def _persist(self, record: JobRecord) -> None:
        index = self._load_index()
        index[record.job_id] = record.model_dump(mode="json")
        self._save_index(index)

    def _load(self, job_id: str) -> JobRecord:
        raw = self._load_index().get(job_id)
        if raw is None:
            raise PhenoPilotError(
                ErrorCode.ARTIFACT_MISSING,
                f"unknown job: {job_id}",
                {"job_id": job_id},
            )
        return JobRecord.model_validate(raw)

    # ------------------------------------------------------------------ #
    # submission / lifecycle
    # ------------------------------------------------------------------ #
    def submit(
        self,
        *,
        kind: str,
        run_id: str,
        work: Callable[[JobRecord], Awaitable[dict[str, Any] | None]],
        idempotency_key: str | None = None,
    ) -> JobRecord:
        """Register and start a background job; dedupes by idempotency key."""
        if idempotency_key is not None:
            for record in self.list_jobs():
                if record.idempotency_key == idempotency_key and record.status in {
                    JobStatus.QUEUED,
                    JobStatus.RUNNING,
                }:
                    return record  # duplicate submission

        record = JobRecord(run_id=run_id, kind=kind, idempotency_key=idempotency_key)
        record.status = JobStatus.RUNNING
        record.started_at = datetime.now(UTC)
        self._persist(record)
        self._job_log(record.job_id).parent.mkdir(parents=True, exist_ok=True)

        task = asyncio.get_running_loop().create_task(self._run(record, work))
        self._tasks[record.job_id] = task
        return record

    def _job_log(self, job_id: str) -> Path:
        return self.jobs_root / job_id / "log.jsonl"

    def log(self, job_id: str, message: str, **data: Any) -> None:
        """Append one structured line to the job's durable log."""
        record = self._load(job_id)
        entry = {
            "ts": datetime.now(UTC).isoformat(),
            "message": message,
            **data,
        }
        log_path = self._job_log(job_id)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
        record = record.model_copy()
        _ = record

    async def _run(
        self,
        record: JobRecord,
        work: Callable[[JobRecord], Awaitable[dict[str, Any] | None]],
    ) -> None:
        try:
            result = await work(record)
            record.status = JobStatus.COMPLETED
            record.progress = 1.0
            record.finished_at = datetime.now(UTC)
            record.result = result
            self._persist(record)
        except asyncio.CancelledError:
            record.status = JobStatus.CANCELLED
            record.finished_at = datetime.now(UTC)
            record.error = "cancelled by user"
            self._persist(record)
            # do not suppress cancellation
            raise
        except Exception as exc:
            record.status = JobStatus.FAILED
            record.finished_at = datetime.now(UTC)
            record.error = f"{type(exc).__name__}: {exc}"
            self._persist(record)

    def set_progress(self, job_id: str, progress: float) -> None:
        record = self._load(job_id)
        record.progress = max(0.0, min(1.0, progress))
        self._persist(record)

    async def cancel(self, job_id: str) -> JobRecord:
        record = self._load(job_id)
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        else:
            record.status = JobStatus.CANCELLED
            record.finished_at = datetime.now(UTC)
            self._persist(record)
        return self._load(job_id)

    # ------------------------------------------------------------------ #
    # queries / recovery
    # ------------------------------------------------------------------ #
    def get(self, job_id: str) -> JobRecord:
        return self._load(job_id)

    def list_jobs(self, run_id: str | None = None) -> list[JobRecord]:
        records = [JobRecord.model_validate(raw) for raw in self._load_index().values()]
        if run_id is not None:
            records = [r for r in records if r.run_id == run_id]
        return sorted(records, key=lambda r: r.created_at)

    def recover_on_startup(self) -> list[JobRecord]:
        """Mark in-flight jobs interrupted; return them for checkpoint resume."""
        recovered: list[JobRecord] = []
        index = self._load_index()
        for raw in index.values():
            record = JobRecord.model_validate(raw)
            if record.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
                record.status = JobStatus.INTERRUPTED
                record.finished_at = datetime.now(UTC)
                record.error = "process restarted while job was in flight"
                index[record.job_id] = record.model_dump(mode="json")
                recovered.append(record)
        if recovered:
            self._save_index(index)
        return recovered

    def read_log(self, job_id: str) -> list[dict[str, Any]]:
        log_path = self._job_log(job_id)
        if not log_path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(json.loads(line))
        return entries
