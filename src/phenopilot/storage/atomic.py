"""Atomic file primitives (PP-004).

All writes go to a temporary file in the same directory and are moved into
place with ``os.replace`` (atomic on POSIX and Windows same-volume). File
data is flushed to disk before the rename so an interrupted process never
leaves a truncated or half-written target behind.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:  # pragma: no cover - platform dependent
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - some filesystems reject dir fsync
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write bytes to ``target`` atomically (tmp file + fsync + rename)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    finally:
        if tmp.exists():  # pragma: no branch - only reached on failure paths
            tmp.unlink(missing_ok=True)


def atomic_write_text(target: Path, text: str) -> None:
    atomic_write_bytes(target, text.encode("utf-8"))


def atomic_write_json(target: Path, payload: Any, *, indent: int = 2) -> None:
    """Write a JSON document atomically with sorted keys for stable diffs."""
    text = json.dumps(payload, indent=indent, sort_keys=True, ensure_ascii=False) + "\n"
    atomic_write_text(target, text)
