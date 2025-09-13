"""``inspect_dataset`` — read-only dataset inventory and quality report
(PP-101; PRD FR-04, 4.1, 11.2).

Contract:

- strict JSON input, machine-readable :class:`ToolResult` output;
- the source tree is scanned read-only and never modified;
- large inventories are written to a run artifact, the tool result keeps
  only bounded summaries;
- deterministic: sorted traversal, stable report ordering, capped sampling
  with an explicit truncation warning.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from pydantic import Field

from phenopilot.schemas.base import PhenoPilotModel
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.schemas.tool_result import ToolResult
from phenopilot.tools.base import DomainTool, ToolContext

TOOL_VERSION = "1.0.0"

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
TABLE_SUFFIXES = frozenset({".csv", ".tsv", ".parquet", ".xlsx"})


class InspectDatasetInput(PhenoPilotModel):
    """Input for ``inspect_dataset`` (PRD 11.2)."""

    data_path: str = Field(min_length=1)
    file_patterns: list[str] = Field(default_factory=lambda: ["**/*"])
    max_files: int = Field(default=20000, ge=1)
    duplicate_key_columns: list[str] = Field(default_factory=list)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_image(path: Path) -> dict[str, Any]:
    """Read-only image probe; returns record with corruption flag."""
    record: dict[str, Any] = {"path": path.name, "kind": "image", "corrupt": False}
    try:
        with Image.open(path) as img:
            record["width"] = int(img.width)
            record["height"] = int(img.height)
            record["mode"] = img.mode
    except Exception:
        record["corrupt"] = True
    return record


def _check_table(path: Path, duplicate_key_columns: list[str]) -> dict[str, Any]:
    """Read-only table probe: shape, missing cells, duplicate keys."""
    record: dict[str, Any] = {"path": path.name, "kind": "table", "corrupt": False}
    try:
        if path.suffix.lower() in {".csv", ".tsv"}:
            frame = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")
        elif path.suffix.lower() == ".parquet":
            frame = pd.read_parquet(path)
        else:
            frame = pd.read_excel(path)
    except Exception as exc:
        record["corrupt"] = True
        record["error"] = type(exc).__name__
        return record

    record["rows"] = len(frame)
    record["columns"] = [str(col) for col in frame.columns]
    missing = {str(col): int(count) for col, count in frame.isna().sum().items() if count}
    record["missing_cells"] = dict(sorted(missing.items()))
    record["total_missing"] = int(sum(missing.values()))

    duplicates: dict[str, Any] = {}
    key_columns = [col for col in duplicate_key_columns if col in frame.columns]
    if key_columns:
        dup_mask = frame.duplicated(subset=key_columns, keep=False)
        duplicates[key_columns[0]] = {
            "duplicate_rows": int(dup_mask.sum()),
            "example_keys": [str(v) for v in frame.loc[dup_mask, key_columns[0]].unique()[:5]],
        }
    record["duplicates"] = duplicates
    return record


def _collect_files(root: Path, patterns: list[str], max_files: int) -> tuple[list[Path], bool]:
    """Deterministic, capped file collection (sorted by path)."""
    files: set[Path] = set()
    if root.is_file():
        return [root], False
    for pattern in patterns:
        for path in root.glob(pattern):
            if path.is_file() and not path.name.startswith("."):
                files.add(path)
                if len(files) > max_files:
                    return sorted(files), True
    return sorted(files), False


def _scan(
    data_path: str, patterns: list[str], max_files: int, duplicate_key_columns: list[str]
) -> dict[str, Any]:
    root = Path(data_path)
    if not root.exists():
        raise PhenoPilotError(
            ErrorCode.ARTIFACT_MISSING,
            f"data path does not exist: {data_path}",
            {"data_path": data_path},
        )

    files, truncated = _collect_files(root, patterns, max_files)
    images: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    others: list[str] = []
    for path in files:
        suffix = path.suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            images.append(_check_image(path))
        elif suffix in TABLE_SUFFIXES:
            tables.append(_check_table(path, duplicate_key_columns))
        else:
            others.append(str(path.relative_to(root) if root.is_dir() else path.name))

    corrupt_images = sum(1 for record in images if record["corrupt"])
    corrupt_tables = sum(1 for record in tables if record["corrupt"])
    total_missing = sum(int(record.get("total_missing", 0)) for record in tables)
    extensions = sorted({path.suffix.lower() for path in files})

    min_width = min((r["width"] for r in images if not r["corrupt"]), default=0)
    min_height = min((r["height"] for r in images if not r["corrupt"]), default=0)

    warnings: list[str] = []
    if truncated:
        warnings.append(f"inventory truncated at max_files={max_files}")
    if corrupt_images:
        warnings.append(f"{corrupt_images} corrupt image(s) detected")
    if corrupt_tables:
        warnings.append(f"{corrupt_tables} unreadable table(s) detected")
    if len(extensions) > 1 and any(
        ext in extensions for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    ):
        warnings.append(f"mixed image formats: {extensions}")
    if total_missing:
        warnings.append(f"{total_missing} missing table cells detected")

    return {
        "root": str(root),
        "file_count": len(files),
        "image_count": len(images),
        "table_count": len(tables),
        "other_count": len(others),
        "extensions": extensions,
        "min_width": int(min_width),
        "min_height": int(min_height),
        "corrupt_images": corrupt_images,
        "corrupt_tables": corrupt_tables,
        "total_missing_cells": total_missing,
        "duplicate_keys": {
            record["path"]: record.get("duplicates", {})
            for record in tables
            if record.get("duplicates")
        },
        "images": images,
        "tables": tables,
        "other_files": sorted(others),
        "warnings": warnings,
        "truncated": truncated,
    }


def _summary(inventory: dict[str, Any]) -> str:
    parts = [
        f"{inventory['file_count']} files",
        f"{inventory['image_count']} images",
        f"{inventory['table_count']} tables",
    ]
    if inventory["corrupt_images"] or inventory["corrupt_tables"]:
        parts.append(f"{inventory['corrupt_images'] + inventory['corrupt_tables']} corrupt")
    if inventory["total_missing_cells"]:
        parts.append(f"{inventory['total_missing_cells']} missing cells")
    return "dataset inspection: " + ", ".join(parts)


async def _inspect_handler(args: InspectDatasetInput, ctx: ToolContext) -> ToolResult:
    inventory = _scan(
        args.data_path, args.file_patterns, args.max_files, args.duplicate_key_columns
    )
    artifact_path = ctx.write_artifact(
        "reports/inspection.json",
        (json.dumps(inventory, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return ToolResult.model_validate(
        {
            "status": "success",
            "summary": _summary(inventory),
            "metrics": {
                "file_count": inventory["file_count"],
                "image_count": inventory["image_count"],
                "table_count": inventory["table_count"],
                "corrupt_count": inventory["corrupt_images"] + inventory["corrupt_tables"],
                "total_missing_cells": inventory["total_missing_cells"],
                "min_width": inventory["min_width"],
                "min_height": inventory["min_height"],
            },
            "warnings": inventory["warnings"],
            "artifacts": [{"type": "report", "path": artifact_path}],
            "provenance": {"tool": "inspect_dataset", "tool_version": TOOL_VERSION},
        }
    )


def build_inspect_dataset_tool() -> DomainTool:
    return DomainTool(
        name="inspect_dataset",
        description=(
            "Read-only inventory of an image/table dataset: counts, formats, "
            "dimensions, missing values, duplicate keys and corrupt files. "
            "Writes a full inventory report artifact; never modifies inputs."
        ),
        input_model=InspectDatasetInput,
        handler=_inspect_handler,
        version=TOOL_VERSION,
        read_only=True,
        idempotent=True,
        timeout_seconds=300.0,
    )
