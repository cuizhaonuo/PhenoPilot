"""Storage layer: run workspaces, atomic writes and event logs (PP-004)."""

from __future__ import annotations

from phenopilot.storage.atomic import atomic_write_bytes, atomic_write_json, atomic_write_text
from phenopilot.storage.events import EventWriter, RunEvent
from phenopilot.storage.path_policy import (
    ensure_directory_within,
    ensure_within,
    hash_file,
)
from phenopilot.storage.run_workspace import RunWorkspace, new_run_id, workspace_for_run

__all__ = [
    "EventWriter",
    "RunEvent",
    "RunWorkspace",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_text",
    "ensure_directory_within",
    "ensure_within",
    "hash_file",
    "new_run_id",
    "workspace_for_run",
]
