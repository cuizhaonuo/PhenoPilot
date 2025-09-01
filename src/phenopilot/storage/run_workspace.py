"""Run workspace: runs/<run_id>/ layout, manifest and artifact index (PP-004).

Standard layout (PRD section 15)::

    runs/<run_id>/
      manifest.json
      final_response.json
      events.jsonl
      inputs/input_manifest.json
      predictions/  tables/  figures/  models/  logs/  reports/

Invariants:

- ``run_id`` is never reusable: creating an existing workspace fails;
- the manifest has a single writer (cross-process ``flock``) and is always
  written atomically, so an interrupted process leaves it readable;
- all writes are contained in this run's directory; research inputs stay
  read-only outside;
- cross-run and path-traversal writes are rejected with stable error codes.
"""

from __future__ import annotations

import fcntl
import json
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from phenopilot.schemas.artifacts import ArtifactRef, ArtifactType
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.schemas.final_response import FinalResponse
from phenopilot.schemas.run_manifest import RunManifest
from phenopilot.storage.atomic import atomic_write_json
from phenopilot.storage.events import EventWriter
from phenopilot.storage.path_policy import ensure_within, hash_file

STANDARD_SUBDIRS = ("inputs", "predictions", "tables", "figures", "models", "logs", "reports")
MANIFEST_NAME = "manifest.json"
EVENTS_NAME = "events.jsonl"
FINAL_RESPONSE_NAME = "final_response.json"


def new_run_id(*prefix: str) -> str:
    """Generate a fresh, never-reused run id: ``run-<date>-<random hex>``."""
    stamp = datetime.now(UTC).strftime("%Y%m%d")
    token = uuid.uuid4().hex[:12]
    parts = ("run", stamp, *prefix, token) if prefix else ("run", stamp, token)
    return "-".join(part.strip("-") for part in parts if part)


class RunWorkspace:
    """Typed handle over one run directory. Not thread-shared: one per writer."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._events = EventWriter(root / EVENTS_NAME, run_id=root.name)

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    @classmethod
    def create(
        cls,
        runs_root: Path,
        run_id: str,
        *,
        goal: str,
        parent_run_id: str | None = None,
    ) -> RunWorkspace:
        """Create a fresh run workspace; refuses to reuse an existing run_id."""
        root = ensure_within(runs_root, runs_root / run_id)
        if root.exists():
            raise PhenoPilotError(
                ErrorCode.RUN_WORKSPACE_EXISTS,
                f"run workspace already exists: {run_id}; run ids are never reused",
                {"run_id": run_id, "root": str(root)},
            )
        for sub in STANDARD_SUBDIRS:
            (root / sub).mkdir(parents=True, exist_ok=False)
        workspace = cls(root)
        manifest = RunManifest.model_validate(
            {
                "run_id": run_id,
                "parent_run_id": parent_run_id,
                "created_at": datetime.now(UTC),
                "goal": goal,
            }
        )
        atomic_write_json(root / MANIFEST_NAME, manifest.model_dump(mode="json"))
        atomic_write_json(
            root / "inputs" / "input_manifest.json",
            {"schema_version": "1.0", "inputs": []},
        )
        workspace._events.append(
            "run_created",
            {"goal": goal, "parent_run_id": parent_run_id},
        )
        return workspace

    # ------------------------------------------------------------------ #
    # path policy
    # ------------------------------------------------------------------ #
    def path_for(self, relative_path: str) -> Path:
        """Resolve a run-relative path, rejecting traversal and escapes."""
        if relative_path.startswith("/"):
            raise PhenoPilotError(
                ErrorCode.PATH_OUTSIDE_RUN,
                "absolute paths are not allowed inside a run workspace",
                {"candidate": relative_path},
            )
        candidate = self.root / relative_path
        return ensure_within(self.root, candidate)

    def writable_path(self, relative_path: str) -> Path:
        """Validate then hand out a writable path inside this run."""
        resolved = self.path_for(relative_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        return resolved

    # ------------------------------------------------------------------ #
    # manifest: single writer
    # ------------------------------------------------------------------ #
    def read_manifest(self) -> RunManifest:
        manifest_path = self.root / MANIFEST_NAME
        try:
            return RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise PhenoPilotError(
                ErrorCode.MANIFEST_CORRUPT,
                "manifest.json is missing from the run workspace",
                {"path": str(manifest_path)},
            ) from exc
        except ValidationError as exc:
            raise PhenoPilotError(
                ErrorCode.MANIFEST_CORRUPT,
                "manifest.json failed schema validation",
                {"path": str(manifest_path), "errors": exc.errors(include_url=False)},
            ) from exc

    def update_manifest(self, mutator: Callable[[RunManifest], RunManifest]) -> RunManifest:
        """Apply ``mutator`` under the manifest lock; atomic, single writer.

        The lock file lives next to the manifest; both cooperative in-process
        writers and external processes serialize on it via ``flock``.
        """
        lock_path = self.root / f"{MANIFEST_NAME}.lock"
        with open(lock_path, "a+b") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                current = self.read_manifest()
                updated = mutator(current)
                if updated.run_id != current.run_id:
                    raise PhenoPilotError(
                        ErrorCode.PATH_CROSS_RUN,
                        "manifest mutation attempted to change run_id",
                        {"run_id": current.run_id, "new_run_id": updated.run_id},
                    )
                atomic_write_json(self.root / MANIFEST_NAME, updated.model_dump(mode="json"))
                return updated
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    # ------------------------------------------------------------------ #
    # events / final response / artifacts
    # ------------------------------------------------------------------ #
    @property
    def events(self) -> EventWriter:
        return self._events

    def read_events(self) -> list[dict[str, object]]:
        return [event.model_dump(mode="json") for event in self._events.read_all()]

    def write_final_response(self, response: FinalResponse) -> Path:
        target = self.root / FINAL_RESPONSE_NAME
        atomic_write_json(target, response.model_dump(mode="json"))
        self._events.append("final_response_written", {"status": response.status})
        return target

    def read_final_response(self) -> FinalResponse | None:
        path = self.root / FINAL_RESPONSE_NAME
        if not path.exists():
            return None
        return FinalResponse.model_validate_json(path.read_text(encoding="utf-8"))

    def write_artifact(self, relative_path: str, data: bytes) -> ArtifactRef:
        """Write an artifact into this run and register it in the manifest."""
        target = self.writable_path(relative_path)
        target.write_bytes(data)
        artifact = ArtifactRef(
            type=_artifact_type_for(relative_path),
            path=f"{Path(relative_path).as_posix()}",
            sha256=hash_file(target),
            status="complete",
        )
        self.register_artifact(artifact)
        return artifact

    def register_artifact(self, artifact: ArtifactRef) -> None:
        """Append an artifact reference to the manifest index (idempotent)."""
        artifact = ArtifactRef.model_validate(dict(artifact))  # coerce dicts
        self.path_for(artifact.path)  # must be inside this run

        def mutate(manifest: RunManifest) -> RunManifest:
            if any(existing.path == artifact.path for existing in manifest.artifacts):
                return manifest
            return manifest.model_copy(update={"artifacts": [*manifest.artifacts, artifact]})

        self.update_manifest(mutate)

    def artifact_index(self) -> list[ArtifactRef]:
        return list(self.read_manifest().artifacts)

    def load_artifact_json(self, relative_path: str) -> dict[str, Any]:
        """Load a JSON artifact previously written into this run."""
        target = self.path_for(relative_path)
        loaded: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
        return loaded

    def read_artifact_table(self, relative_path: str) -> Any:
        """Load a tabular artifact (Parquet/CSV) into a DataFrame."""
        import pandas as pd

        target = self.path_for(relative_path)
        if target.suffix == ".parquet":
            return pd.read_parquet(target)
        return pd.read_csv(target)


def workspace_for_run(runs_root: Path, run_id: str) -> RunWorkspace:
    """Open an existing run workspace (read or resume); must exist."""
    root = runs_root / run_id
    if not root.is_dir():
        raise PhenoPilotError(
            ErrorCode.ARTIFACT_MISSING,
            f"run workspace does not exist: {run_id}",
            {"run_id": run_id, "runs_root": str(runs_root)},
        )
    return RunWorkspace(root)


def _artifact_type_for(relative_path: str) -> ArtifactType:
    suffix = Path(relative_path).suffix.lower()
    lookup: dict[str, ArtifactType] = {
        ".csv": "table",
        ".parquet": "table",
        ".json": "report",
        ".jsonl": "log",
        ".png": "figure",
        ".svg": "figure",
        ".pdf": "figure",
        ".tif": "image",
        ".tiff": "image",
        ".jpg": "image",
        ".jpeg": "image",
    }
    return lookup.get(suffix, "other")
