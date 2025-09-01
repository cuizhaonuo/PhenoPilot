"""Path containment policy shared by storage and security layers (PP-004/PP-008).

Rules (PRD 16.1):

- file access is limited to the data read-only root and the current run
  writable root;
- resolution follows symlinks, so a link that escapes the root is rejected;
- all rejections carry stable ``PP-RUN-*`` error codes and are auditable.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from phenopilot.schemas.errors import ErrorCode, PhenoPilotError


def _resolve(path: Path) -> Path:
    """Resolve a path including symlinks, without requiring existence."""
    return Path(os.path.realpath(path))


def ensure_within(root: Path, candidate: Path, *, must_exist: bool = False) -> Path:
    """Return the resolved ``candidate`` guaranteed to stay inside ``root``.

    Raises:
        PhenoPilotError: ``PATH_OUTSIDE_RUN`` when the candidate escapes the
            root (including via symlink or ``..`` segments), ``INPUT_PATH_READONLY``
            style missing-file errors when ``must_exist`` and absent.
    """
    root_resolved = _resolve(root)
    candidate_resolved = _resolve(candidate)
    try:
        candidate_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise PhenoPilotError(
            ErrorCode.PATH_OUTSIDE_RUN,
            f"path escapes allowed root: {candidate} is not inside {root}",
            {"candidate": str(candidate), "root": str(root)},
        ) from exc
    if must_exist and not candidate_resolved.exists():
        raise PhenoPilotError(
            ErrorCode.ARTIFACT_MISSING,
            f"required path does not exist: {candidate}",
            {"candidate": str(candidate)},
        )
    return candidate_resolved


def ensure_directory_within(root: Path, candidate: Path) -> Path:
    """Like :func:`ensure_within` but also requires a directory."""
    resolved = ensure_within(root, candidate)
    if not resolved.is_dir():
        raise PhenoPilotError(
            ErrorCode.PATH_OUTSIDE_RUN,
            f"expected a directory inside the allowed root: {candidate}",
            {"candidate": str(candidate), "root": str(root)},
        )
    return resolved


def ensure_input_readable(input_root: Path, candidate: Path) -> Path:
    """Research inputs are read-only: verify presence, never writability.

    The resolved path must exist and stay inside ``input_root``; symlink
    escapes are rejected.
    """
    return ensure_within(input_root, candidate, must_exist=True)


def hash_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Streaming SHA-256 of a file (hex)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
