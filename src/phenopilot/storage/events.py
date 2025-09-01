"""Events JSONL writer (PP-004, PP-009).

``runs/<run_id>/events.jsonl`` is the audit stream for a run. Requirements:

- concurrent appends (threads and processes) never corrupt the file:
  one ``write()`` of a complete line under an exclusive ``flock``;
- every line is a complete JSON object (schema-validated ``RunEvent``);
- payloads are redacted before they reach this layer (defense in depth).
"""

from __future__ import annotations

import fcntl
import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from phenopilot.schemas.base import PhenoPilotModel, RunId
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError


class RunEvent(PhenoPilotModel):
    """One audit event line in ``events.jsonl``."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_id: RunId
    session_id: str | None = None
    event_type: str = Field(min_length=1, max_length=64)
    status: str | None = None
    duration_ms: float | None = Field(default=None, ge=0)
    data: dict[str, Any] = Field(default_factory=dict)


class EventWriter:
    """Append-only JSONL writer safe under concurrency.

    Each append performs a single ``write()`` of the serialized line while
    holding an exclusive ``flock`` on the events file, which serializes
    writers across threads and processes and keeps lines intact.
    """

    def __init__(self, path: Path, run_id: str, *, session_id: str | None = None) -> None:
        self.path = path
        self.run_id = run_id
        self.session_id = session_id
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(
        self, event_type: str, data: dict[str, Any] | None = None, **fields: Any
    ) -> RunEvent:
        """Record one event; returns the stored :class:`RunEvent`."""
        event = RunEvent.model_validate(
            {
                "run_id": self.run_id,
                "session_id": fields.pop("session_id", self.session_id),
                "event_type": event_type,
                "data": data or {},
                **fields,
            }
        )
        line = event.model_dump_json() + "\n"
        encoded = line.encode("utf-8")
        # O_APPEND guarantees the write lands at the end atomically; the
        # flock additionally serializes multi-line writers cross-process.
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.write(fd, encoded)
            os.fsync(fd)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
        return event

    def read_all(self) -> list[RunEvent]:
        """Load every event, tolerating a missing file (no events yet).

        Corrupted lines raise a stable error instead of being skipped: the
        audit trail must not be silently truncated.
        """
        if not self.path.exists():
            return []
        events: list[RunEvent] = []
        with open(self.path, encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(RunEvent.model_validate(json.loads(line)))
                except Exception as exc:
                    raise PhenoPilotError(
                        ErrorCode.SCHEMA_VALIDATION_FAILED,
                        f"events.jsonl line {line_number} is corrupt",
                        {"path": str(self.path), "line": line_number},
                    ) from exc
        return events
