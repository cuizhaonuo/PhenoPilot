"""Versioned JSON Schema export for all PhenoPilot contracts (PP-003).

Schemas are deterministic for a given package version: the same model always
produces byte-identical JSON Schema output (sorted keys, stable field order).
Consumers (external tools, CI, docs) can snapshot and diff these files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from phenopilot.schemas.base import PHENOPILOT_SCHEMA_VERSION
from phenopilot.schemas.budget import BudgetDecision, BudgetPolicy, BudgetUsage
from phenopilot.schemas.delegation import DelegationEnvelope, SubagentResult
from phenopilot.schemas.final_response import FinalResponse
from phenopilot.schemas.run_manifest import RunManifest
from phenopilot.schemas.tool_result import ToolResult

#: Registry of exported contracts, in stable order.
CONTRACT_MODELS: dict[str, type[Any]] = {
    "ToolResult": ToolResult,
    "FinalResponse": FinalResponse,
    "RunManifest": RunManifest,
    "DelegationEnvelope": DelegationEnvelope,
    "SubagentResult": SubagentResult,
    "BudgetPolicy": BudgetPolicy,
    "BudgetUsage": BudgetUsage,
    "BudgetDecision": BudgetDecision,
}


def json_schema_for(model: type[Any]) -> dict[str, Any]:
    """Deterministic JSON Schema dict for one contract model."""
    schema: dict[str, Any] = model.model_json_schema()
    normalized: dict[str, Any] = json.loads(json.dumps(schema, sort_keys=True))
    return normalized


def export_json_schemas(output_dir: Path) -> dict[str, dict[str, Any]]:
    """Write ``<ContractName>.schema.json`` files; returns the exported dicts.

    The export is atomic per file (write to temp, then rename) so concurrent
    readers never observe partial files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, dict[str, Any]] = {}
    for name, model in CONTRACT_MODELS.items():
        schema = json_schema_for(model)
        target = output_dir / f"{name}.{PHENOPILOT_SCHEMA_VERSION}.schema.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(target)
        exported[name] = schema
    return exported
