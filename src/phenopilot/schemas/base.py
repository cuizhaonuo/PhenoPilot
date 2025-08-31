"""Contract base and shared type helpers for PhenoPilot schemas (PP-003)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

#: Bump only for breaking contract changes; readers must reject unknown
#: versions with ``ErrorCode.SCHEMA_VERSION_UNSUPPORTED``.
PHENOPILOT_SCHEMA_VERSION: Literal["1.0"] = "1.0"

SchemaVersion = Literal["1.0"]

RunId = Annotated[
    str, Field(pattern=r"^run-[A-Za-z0-9][A-Za-z0-9_.-]{3,63}$", examples=["run-20250101-abcd1234"])
]
TaskId = Annotated[
    str, Field(pattern=r"^task-[A-Za-z0-9][A-Za-z0-9_.-]{3,63}$", examples=["task-1-inspect"])
]
SessionId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{7,127}$")]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

#: Artifact paths are always workspace-relative, never absolute, never ``..``.
#: Rust regex (pydantic-core) has no lookahead, so traversal is rejected by
#: excluding a leading ``.`` or ``/`` in the first-character class; segment
#: validation additionally lives in :class:`ArtifactRef`.
RelativePath = Annotated[
    str,
    Field(
        pattern=r"^[^/.\\\x00-\x1f][^\x00-\x1f\"\\]*$",
        min_length=1,
        max_length=1024,
    ),
]


class PhenoPilotModel(BaseModel):
    """Base for all wire contracts.

    - ``extra="forbid"``: unknown keyword fields are rejected, catching
      silent contract drift between tools, agents and storage.
    - ``frozen``: contracts are immutable value objects; updates create new
      instances (manifests are updated by the single writer, never mutated).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: SchemaVersion = PHENOPILOT_SCHEMA_VERSION
