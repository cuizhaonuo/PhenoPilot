"""Session↔run mapping and recovery/fork services (PP-010; PRD FR-10, 9.1).

The durable mapping lives next to the runs root in a single JSON document
(``session_map.json``) guarded by a file lock and atomic replacement, so a
process restart can always resolve the most recent session for a run.

Resume/fork targets are validated before use:

- the run workspace and manifest must exist and agree with the mapping;
- user and permission context must match the original run (no accidental
  cross-context resume);
- schema_version must be supported.
"""

from __future__ import annotations

import fcntl
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError

from phenopilot.schemas.base import PHENOPILOT_SCHEMA_VERSION, PhenoPilotModel, SchemaVersion
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.schemas.run_manifest import RunManifest
from phenopilot.storage.atomic import atomic_write_json

MAP_FILENAME = "session_map.json"


class SessionMapEntry(PhenoPilotModel):
    """One run↔session binding with its security context."""

    run_id: str
    session_id: str
    status: str = "running"
    permission_mode: str = "default"
    user: str = "local"
    schema_version: SchemaVersion = PHENOPILOT_SCHEMA_VERSION
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    parent_run_id: str | None = None
    forked: bool = False


@dataclass
class ResumeTarget:
    """A validated resume/fork instruction for the runner."""

    run_id: str
    session_id: str
    fork_session: bool
    permission_mode: str


class SessionMapStore:
    """Durable run↔session mapping (single JSON file, lock + atomic write)."""

    def __init__(self, runs_root: Path) -> None:
        self.path = runs_root / MAP_FILENAME

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PhenoPilotError(
                ErrorCode.SESSION_MAP_CORRUPT,
                "session map is not valid JSON",
                {"path": str(self.path), "reason": str(exc)},
            ) from exc
        if not isinstance(raw, dict):
            raise PhenoPilotError(
                ErrorCode.SESSION_MAP_CORRUPT,
                "session map must be a JSON object keyed by run id",
                {"path": str(self.path)},
            )
        return raw

    def _save(self, mapping: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(".lock")
        with open(lock_path, "a+b") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                atomic_write_json(self.path, mapping)
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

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
        mapping = self._load()
        mapping[run_id] = entry.model_dump(mode="json")
        self._save(mapping)
        return entry

    def get_for_run(self, run_id: str) -> SessionMapEntry | None:
        raw = self._load().get(run_id)
        if raw is None:
            return None
        try:
            return SessionMapEntry.model_validate(raw)
        except ValidationError as exc:
            raise PhenoPilotError(
                ErrorCode.SESSION_MAP_CORRUPT,
                f"session map entry for run {run_id} failed validation",
                {"run_id": run_id, "errors": exc.errors(include_url=False)},
            ) from exc

    def get_for_session(self, session_id: str) -> list[SessionMapEntry]:
        return [
            entry
            for entry in (self.get_for_run(run_id) for run_id in self._load())
            if entry is not None and entry.session_id == session_id
        ]

    def clear_run(self, run_id: str) -> None:
        mapping = self._load()
        mapping.pop(run_id, None)
        self._save(mapping)


class SessionRecoveryService:
    """Validates and prepares resume/fork operations."""

    def __init__(
        self,
        runs_root: Path,
        store: SessionMapStore | None = None,
        *,
        user: str = "local",
        permission_mode: str = "default",
    ) -> None:
        self.runs_root = runs_root
        self.store = store or SessionMapStore(runs_root)
        self.user = user
        self.permission_mode = permission_mode

    def _workspace_manifest(self, run_id: str) -> RunManifest:
        manifest_path = self.runs_root / run_id / "manifest.json"
        if not manifest_path.is_file():
            raise PhenoPilotError(
                ErrorCode.ARTIFACT_MISSING,
                f"run workspace for {run_id} does not exist or lacks a manifest",
                {"run_id": run_id},
            )
        try:
            return RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        except ValidationError as exc:
            raise PhenoPilotError(
                ErrorCode.MANIFEST_CORRUPT,
                f"manifest for run {run_id} failed schema validation",
                {"run_id": run_id, "errors": exc.errors(include_url=False)},
            ) from exc

    def _check_context(self, entry: SessionMapEntry) -> None:
        if entry.user != self.user:
            raise PhenoPilotError(
                ErrorCode.SESSION_MISMATCH,
                "session belongs to a different user; cross-user resume is not permitted",
                {"run_id": entry.run_id, "entry_user": entry.user, "current_user": self.user},
            )
        if entry.permission_mode != self.permission_mode:
            raise PhenoPilotError(
                ErrorCode.SESSION_MISMATCH,
                "session was created under a different permission mode; refusing "
                "to resume across security contexts",
                {
                    "run_id": entry.run_id,
                    "entry_mode": entry.permission_mode,
                    "current_mode": self.permission_mode,
                },
            )

    def prepare_resume(self, run_id: str) -> ResumeTarget:
        """Resolve a durable mapping into a validated resume target."""
        entry = self.store.get_for_run(run_id)
        if entry is None:
            raise PhenoPilotError(
                ErrorCode.SESSION_NOT_FOUND,
                f"no persisted session for run {run_id}",
                {"run_id": run_id},
            )
        self._check_context(entry)
        manifest = self._workspace_manifest(run_id)
        if manifest.session_id and manifest.session_id != entry.session_id:
            raise PhenoPilotError(
                ErrorCode.SESSION_MISMATCH,
                "manifest and session map disagree about the session id",
                {
                    "run_id": run_id,
                    "manifest_session": manifest.session_id,
                    "map_session": entry.session_id,
                },
            )
        return ResumeTarget(
            run_id=run_id,
            session_id=entry.session_id,
            fork_session=False,
            permission_mode=entry.permission_mode,
        )

    def prepare_fork(self, run_id: str, *, goal: str) -> tuple[ResumeTarget, RunManifest]:
        """Fork a run: child workspace + resumed session; parent untouched."""
        entry = self.store.get_for_run(run_id)
        if entry is None:
            raise PhenoPilotError(
                ErrorCode.SESSION_NOT_FOUND,
                f"no persisted session for run {run_id}",
                {"run_id": run_id},
            )
        self._check_context(entry)
        manifest = self._workspace_manifest(run_id)

        from phenopilot.storage.run_workspace import RunWorkspace, new_run_id

        child_id = new_run_id()
        RunWorkspace.create(self.runs_root, child_id, goal=goal, parent_run_id=run_id)
        self.store.set_run_session(
            child_id,
            entry.session_id,
            status="running",
            permission_mode=entry.permission_mode,
            user=entry.user,
            parent_run_id=run_id,
            forked=True,
        )
        target = ResumeTarget(
            run_id=child_id,
            session_id=entry.session_id,
            fork_session=True,
            permission_mode=entry.permission_mode,
        )
        return target, manifest


def session_store_for(runs_root: Path) -> SessionMapStore:
    """Convenience factory used by the CLI; the map lives beside runs/."""
    runs_root.mkdir(parents=True, exist_ok=True)
    return SessionMapStore(runs_root)
