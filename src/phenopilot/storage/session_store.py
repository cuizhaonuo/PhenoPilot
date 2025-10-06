"""Pluggable session store abstraction (PP-305; PRD 9.1, 14).

The local JSON/JSONL store stays the MVP implementation; this module extracts
the minimal interface any future backend (e.g. a database in a multi-host
deployment) must satisfy, together with conformance tests. No database is
introduced in the MVP.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from phenopilot.storage.session_map import SessionMapEntry, SessionMapStore


@runtime_checkable
class SessionStore(Protocol):
    """Minimal durable run↔session mapping interface."""

    def set_run_session(
        self,
        run_id: str,
        session_id: str,
        *,
        status: str = "running",
        permission_mode: str = "default",
        user: str = "local",
        parent_run_id: str | None = None,
        forked: bool = False,
    ) -> SessionMapEntry: ...

    def get_for_run(self, run_id: str) -> SessionMapEntry | None: ...

    def get_for_session(self, session_id: str) -> list[SessionMapEntry]: ...

    def clear_run(self, run_id: str) -> None: ...

    def list_entries(self) -> list[SessionMapEntry]: ...

    def migration_version(self) -> int: ...


class InMemorySessionStore:
    """Reference in-memory implementation for conformance tests."""

    def __init__(self) -> None:
        self._entries: dict[str, SessionMapEntry] = {}
        self.version = 1

    def set_run_session(
        self,
        run_id: str,
        session_id: str,
        *,
        status: str = "running",
        permission_mode: str = "default",
        user: str = "local",
        parent_run_id: str | None = None,
        forked: bool = False,
    ) -> SessionMapEntry:
        entry = SessionMapEntry.model_validate(
            {
                "run_id": run_id,
                "session_id": session_id,
                "status": status,
                "permission_mode": permission_mode,
                "user": user,
                "parent_run_id": parent_run_id,
                "forked": forked,
            }
        )
        self._entries[run_id] = entry
        return entry

    def get_for_run(self, run_id: str) -> SessionMapEntry | None:
        return self._entries.get(run_id)

    def get_for_session(self, session_id: str) -> list[SessionMapEntry]:
        return [entry for entry in self._entries.values() if entry.session_id == session_id]

    def clear_run(self, run_id: str) -> None:
        self._entries.pop(run_id, None)

    def list_entries(self) -> list[SessionMapEntry]:
        return list(self._entries.values())

    def migration_version(self) -> int:
        return self.version


class JsonSessionStore(SessionMapStore):
    """The MVP implementation: the existing locked JSON file store."""

    def list_entries(self) -> list[SessionMapEntry]:
        return [
            entry
            for entry in (self.get_for_run(run_id) for run_id in self._load())
            if entry is not None
        ]

    def migration_version(self) -> int:
        return 1
