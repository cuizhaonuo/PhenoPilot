"""``search_literature`` — controlled literature retrieval (PP-209; PRD 12.4, 7.4).

Rules:

- network access happens ONLY after explicit approval; the fetch function is
  injected (``configure_fetch``) — without configuration every call fails
  closed with ``NETWORK_NOT_PERMITTED``;
- every result records source identifier, URL and access time;
- results are cached in the run workspace for auditability;
- the boundary between literature facts and agent inference is the agent's
  responsibility; this tool only returns sourced raw results.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import Field

from phenopilot.schemas.base import PhenoPilotModel
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.schemas.tool_result import ToolResult
from phenopilot.tools.base import DomainTool, ToolContext

TOOL_VERSION = "1.0.0"

#: Injectable fetch function: (query, max_results) -> list[result dict].
#: Configured only by explicitly approved integration code (PP-209); tests
#: monkeypatch it. Default: fail closed.
_fetch_fn: Callable[[str, int], list[dict[str, Any]]] | None = None


def configure_fetch(fn: Callable[[str, int], list[dict[str, Any]]] | None) -> None:
    """Install (or remove) the network fetch function. Audited at call time."""
    global _fetch_fn
    _fetch_fn = fn


class SearchLiteratureInput(PhenoPilotModel):
    query: str = Field(min_length=1, max_length=500)
    max_results: int = Field(default=5, ge=1, le=50)
    approved: bool = False
    sources: list[str] = Field(default_factory=lambda: ["configured-local"])


async def _search_handler(args: SearchLiteratureInput, ctx: ToolContext) -> ToolResult:
    provenance = {"tool": "search_literature", "tool_version": TOOL_VERSION}
    if ctx.workspace is None:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": "literature search requires a bound run workspace",
                "error_code": ErrorCode.PATH_OUTSIDE_RUN.value,
                "provenance": provenance,
            }
        )
    if not args.approved:
        ctx.workspace.events.append(
            "literature_search_blocked",
            {"query": args.query, "reason": "not approved"},
        )
        return ToolResult.model_validate(
            {
                "status": "needs_approval",
                "summary": (
                    f"literature search '{args.query[:80]}' requires approval: "
                    "a network/configured-source query will be issued and the "
                    "query text recorded"
                ),
                "provenance": provenance,
            }
        )

    if _fetch_fn is None:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": (
                    "no literature source is configured; network retrieval "
                    "fails closed until an approved source is configured"
                ),
                "error_code": ErrorCode.NETWORK_NOT_PERMITTED.value,
                "provenance": provenance,
            }
        )

    try:
        raw_results = _fetch_fn(args.query, args.max_results)
    except PhenoPilotError as exc:
        # network failures must not block local analysis (PRD 12.4)
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": f"literature retrieval failed: {exc.message}",
                "error_code": exc.code.value,
                "provenance": provenance,
            }
        )
    except Exception as exc:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": f"literature retrieval failed: {exc}",
                "error_code": ErrorCode.NETWORK_NOT_PERMITTED.value,
                "provenance": provenance,
            }
        )

    accessed_at = datetime.now(UTC).isoformat()
    results = [
        {
            "title": str(r.get("title", "")),
            "source": str(r.get("source", "")),
            "url": str(r.get("url", "")),
            "snippet": str(r.get("snippet", ""))[:500],
            "accessed_at": accessed_at,
        }
        for r in raw_results[: args.max_results]
    ]
    cache = {
        "schema_version": "1.0",
        "query": args.query,
        "accessed_at": accessed_at,
        "sources": args.sources,
        "results": results,
    }
    cache_path = ctx.write_artifact(
        "reports/literature_cache.json",
        (json.dumps(cache, indent=2, sort_keys=True) + "\n").encode(),
    )
    ctx.workspace.events.append(
        "literature_search_executed",
        {"query": args.query, "results": len(results), "sources": args.sources},
    )
    return ToolResult.model_validate(
        {
            "status": "success",
            "summary": (
                f"{len(results)} sourced result(s) for '{args.query[:80]}'; "
                "each carries source, url and access time; agent conclusions "
                "must cite them, never fabricate references"
            ),
            "metrics": {"results": len(results)},
            "artifacts": [{"type": "report", "path": cache_path}],
            "provenance": provenance,
        }
    )


def build_search_literature_tool() -> DomainTool:
    return DomainTool(
        name="search_literature",
        description=(
            "Search configured literature sources with explicit approval; "
            "returns sourced results (title/source/url/access time) cached "
            "in the run for auditability."
        ),
        input_model=SearchLiteratureInput,
        handler=_search_handler,
        version=TOOL_VERSION,
        read_only=True,
        idempotent=True,
        timeout_seconds=120.0,
    )
