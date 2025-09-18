"""``merge_metadata`` — explicit-key merge with QC (PP-106; PRD FR-04, FR-06).

Merge rules (PRD 12.1 step 8):

- the join key is explicit, never inferred;
- unexpected cardinality (one-to-many / many-to-many) is rejected by default;
- unmatched samples and duplicate keys are reported, never dropped silently;
- inputs are read-only; outputs land in the run workspace.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import Field

from phenopilot.schemas.base import PhenoPilotModel
from phenopilot.schemas.tool_result import ToolResult
from phenopilot.tools.base import DomainTool, ToolContext
from phenopilot.tools.vision_tools import _read_frame_ref, _resolve_ref

TOOL_VERSION = "1.0.0"


class MergeMetadataInput(PhenoPilotModel):
    traits_ref: str = Field(min_length=1)
    metadata_path: str = Field(min_length=1)
    join_key_left: str = Field(min_length=1)
    join_key_right: str = Field(min_length=1)
    expected_cardinality: Literal["one_to_one", "many_to_one", "one_to_many"] = "one_to_one"
    approved: bool = False


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def _frame_to_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


async def _merge_handler(args: MergeMetadataInput, ctx: ToolContext) -> ToolResult:
    provenance = {"tool": "merge_metadata", "tool_version": TOOL_VERSION}

    traits = _read_frame_ref(args.traits_ref)
    metadata_path = Path(_resolve_ref(args.metadata_path))
    if not metadata_path.is_file():
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": f"metadata file not found: {args.metadata_path}",
                "error_code": "PP-RUN-006",
                "provenance": provenance,
            }
        )
    metadata = _read_table(metadata_path)

    if args.join_key_left not in traits.columns:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": f"join key {args.join_key_left!r} missing from traits table",
                "error_code": "PP-TLS-002",
                "provenance": provenance,
            }
        )
    if args.join_key_right not in metadata.columns:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": f"join key {args.join_key_right!r} missing from metadata table",
                "error_code": "PP-TLS-002",
                "provenance": provenance,
            }
        )

    # --- cardinality guard (PRD: unexpected merges default to reject) ---
    left_dupes = int(traits[args.join_key_left].duplicated().sum())
    right_dupes = int(metadata[args.join_key_right].duplicated().sum())
    if args.expected_cardinality == "one_to_one" and (left_dupes or right_dupes):
        return ToolResult.model_validate(
            {
                "status": "needs_approval",
                "summary": (
                    f"duplicate join keys detected (traits: {left_dupes}, "
                    f"metadata: {right_dupes}); one_to_one merge requires approval"
                ),
                "provenance": provenance,
            }
        )
    if args.expected_cardinality in {"one_to_many", "many_to_many"} and not args.approved:
        return ToolResult.model_validate(
            {
                "status": "needs_approval",
                "summary": f"{args.expected_cardinality} merge changes row counts "
                "and requires explicit user approval",
                "provenance": provenance,
            }
        )

    validate_arg: str = {
        "one_to_one": "one_to_one",
        "many_to_one": "many_to_one",
        "one_to_many": "one_to_many",
    }[args.expected_cardinality]
    merged = traits.merge(
        metadata,
        left_on=args.join_key_left,
        right_on=args.join_key_right,
        how="left",
        indicator=True,
        validate=validate_arg,  # type: ignore[arg-type]
    )
    unmatched_series = merged.loc[merged["_merge"] == "left_only", args.join_key_left]
    unmatched: list[Any] = [str(v) for v in unmatched_series.tolist()]
    extra = set(metadata[args.join_key_right]) - set(traits[args.join_key_left])

    table_path = ctx.write_artifact(
        "tables/merged.parquet", _frame_to_bytes(merged.drop(columns=["_merge"]))
    )
    csv_path = ctx.write_artifact(
        "tables/merged.csv", merged.drop(columns=["_merge"]).to_csv(index=False).encode()
    )
    qc: dict[str, Any] = {
        "traits_rows": len(traits),
        "metadata_rows": len(metadata),
        "merged_rows": len(merged),
        "row_change": int(len(merged) - len(traits)),
        "unmatched_traits": unmatched,
        "unmatched_metadata": sorted(str(v) for v in extra),
        "duplicate_keys_left": left_dupes,
        "duplicate_keys_right": right_dupes,
        "expected_cardinality": args.expected_cardinality,
        "join_keys": [args.join_key_left, args.join_key_right],
        "columns": [str(c) for c in merged.columns if c != "_merge"],
    }
    qc_path = ctx.write_artifact(
        "reports/metadata_qc.json", (json.dumps(qc, indent=2, sort_keys=True) + "\n").encode()
    )

    warnings: list[str] = []
    if qc["unmatched_traits"]:
        warnings.append(f"{len(qc['unmatched_traits'])} trait rows without metadata")
    if qc["unmatched_metadata"]:
        warnings.append(f"{len(qc['unmatched_metadata'])} metadata rows without traits")
    if qc["row_change"] != 0:
        warnings.append(f"row count changed by {qc['row_change']}")

    return ToolResult.model_validate(
        {
            "status": "success",
            "summary": (
                f"merged {len(traits)} trait rows with {len(metadata)} metadata rows "
                f"-> {len(merged)} rows on {args.join_key_left}={args.join_key_right}"
            ),
            "metrics": {k: v for k, v in qc.items() if isinstance(v, int)},
            "warnings": warnings,
            "artifacts": [
                {"type": "table", "path": table_path},
                {"type": "table", "path": csv_path},
                {"type": "report", "path": qc_path},
            ],
            "provenance": provenance,
        }
    )


def build_merge_metadata_tool() -> DomainTool:
    return DomainTool(
        name="merge_metadata",
        description=(
            "Merge a traits table with experiment metadata on explicit join "
            "keys with cardinality validation; unmatched rows and duplicates "
            "are reported in a QC artifact."
        ),
        input_model=MergeMetadataInput,
        handler=_merge_handler,
        version=TOOL_VERSION,
        read_only=True,
        idempotent=True,
    )
