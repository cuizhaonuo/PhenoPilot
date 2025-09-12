"""Versioned Skills infrastructure (PP-016; PRD FR-14, 5.6, 19.2).

Skills are operation knowledge stored as ``.claude/skills/<name>/SKILL.md``.
Loading a Skill never widens tool permissions; it only documents the process.

The registry provides:

- project-level discovery with frontmatter validation;
- explicit loading by name with version compatibility checks;
- per-run usage recording (skill name + version into the manifest).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.schemas.run_manifest import SkillUsageRecord
from phenopilot.storage import RunWorkspace

SKILLS_DIR_RELATIVE = Path(".claude/skills")
FRONTMATTER_PATTERN = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
KEY_VALUE_PATTERN = re.compile(r"^([a-z_]+):\s*(.+?)\s*$", re.MULTILINE)

#: Backward-compatibility floor: registries refuse skills older than this.
MIN_SUPPORTED_SKILL_VERSION = "1.0.0"


@dataclass(frozen=True)
class SkillSpec:
    """One discovered Skill."""

    name: str
    version: str
    description: str
    path: Path

    def usage_record(self) -> SkillUsageRecord:
        return SkillUsageRecord.model_validate(
            {"name": self.name, "version": self.version, "path": self.path.name}
        )


def _parse_frontmatter(text: str) -> dict[str, str]:
    match = FRONTMATTER_PATTERN.match(text)
    if match is None:
        raise ValueError("missing YAML frontmatter block (--- name: ... ---)")
    meta = dict(KEY_VALUE_PATTERN.findall(match.group(1)))
    return meta


def parse_skill_file(path: Path) -> SkillSpec:
    """Parse and validate one SKILL.md; raises ValueError when malformed."""
    text = path.read_text(encoding="utf-8")
    try:
        meta = _parse_frontmatter(text)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    missing = [key for key in ("name", "description", "version") if key not in meta]
    if missing:
        raise ValueError(f"{path}: frontmatter missing {', '.join(missing)}")
    if meta["name"] != path.parent.name:
        raise ValueError(
            f"{path}: frontmatter name {meta['name']!r} does not match directory "
            f"{path.parent.name!r}"
        )
    if not re.match(r"^\d+\.\d+\.\d+$", meta["version"]):
        raise ValueError(f"{path}: version {meta['version']!r} is not semver")
    return SkillSpec(
        name=meta["name"],
        version=meta["version"],
        description=meta["description"],
        path=path,
    )


def _version_tuple(version: str) -> tuple[int, int, int]:
    return tuple(int(part) for part in version.split("."))  # type: ignore[return-value]


class SkillRegistry:
    """Discovers and loads project Skills; records usage per run."""

    def __init__(self, project_root: Path) -> None:
        self.skills_dir = project_root / SKILLS_DIR_RELATIVE

    def discover(self) -> list[SkillSpec]:
        """Find every well-formed Skill; malformed ones are named errors."""
        if not self.skills_dir.is_dir():
            raise PhenoPilotError(
                ErrorCode.SKILL_UNKNOWN,
                f"skills directory not found: {SKILLS_DIR_RELATIVE}",
                {"path": str(self.skills_dir)},
            )
        skills: list[SkillSpec] = []
        for skill_md in sorted(self.skills_dir.glob("*/SKILL.md")):
            try:
                skills.append(parse_skill_file(skill_md))
            except ValueError as exc:
                raise PhenoPilotError(
                    ErrorCode.SKILL_UNKNOWN,
                    str(exc),
                    {"path": str(skill_md)},
                ) from exc
        return skills

    def get(self, name: str, *, min_version: str | None = None) -> SkillSpec:
        """Load one Skill by name with an optional version floor."""
        for skill in self.discover():
            if skill.name == name:
                if min_version is not None and _version_tuple(skill.version) < _version_tuple(
                    min_version
                ):
                    raise PhenoPilotError(
                        ErrorCode.SKILL_VERSION_INCOMPATIBLE,
                        f"skill {name} version {skill.version} is older than the "
                        f"required {min_version}",
                        {"skill": name, "found": skill.version, "required": min_version},
                    )
                return skill
        raise PhenoPilotError(
            ErrorCode.SKILL_UNKNOWN,
            f"skill {name!r} not found in {SKILLS_DIR_RELATIVE}",
            {"skill": name},
        )

    def record_usage(self, workspace: RunWorkspace, skill: SkillSpec) -> None:
        """Pin the used Skill version into the run manifest (idempotent)."""

        def mutate(manifest: Any) -> Any:
            if any(record.name == skill.name for record in manifest.skills):
                return manifest
            return manifest.model_copy(update={"skills": [*manifest.skills, skill.usage_record()]})

        workspace.update_manifest(mutate)
        workspace.events.append(
            "skill_loaded",
            {"skill": skill.name, "version": skill.version},
        )


def expected_skill_names() -> list[str]:
    """The six PRD Skills every project must ship (discovery order)."""
    return sorted(
        [
            "phenotype-extraction",
            "metadata-qc-and-merge",
            "repeated-measures-analysis",
            "trait-visualization",
            "vision-model-training",
            "run-reproducibility-audit",
        ]
    )
