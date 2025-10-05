"""Optional OpenTelemetry mapping (PP-304; PRD 9.2, 11.6).

JSONL event logging stays the default local record; OpenTelemetry is an
optional extra that maps runs, tools and MCP activity onto spans:

- enabled only when ``PHENOPILOT_OTEL=1`` AND the ``opentelemetry-api``
  package is importable; otherwise a no-op implementation is returned so
  the default path never depends on OTel;
- spans carry only names, ids, statuses and durations — never payloads,
  prompts or research data (PRD 20).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Protocol


class TelemetrySpan(Protocol):
    """Minimal span surface used by PhenoPilot."""

    def set_attribute(self, key: str, value: Any) -> None: ...

    def record_exception(self, exc: BaseException) -> None: ...

    def end(self) -> None: ...


class Telemetry(Protocol):
    """Minimal telemetry surface: span creation only."""

    def start_span(self, name: str, attributes: dict[str, Any] | None = None) -> TelemetrySpan: ...


@dataclass
class NoopSpan:
    attributes: dict[str, Any] = field(default_factory=dict)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value  # kept in-memory for tests, never exported

    def record_exception(self, exc: BaseException) -> None:
        self.attributes["exception"] = type(exc).__name__

    def end(self) -> None:
        return None


@dataclass
class NoopTelemetry:
    """Default implementation: zero dependencies, zero export."""

    spans: list[NoopSpan] = field(default_factory=list)

    def start_span(self, name: str, attributes: dict[str, Any] | None = None) -> TelemetrySpan:
        span = NoopSpan(attributes=dict(attributes or {}))
        self.spans.append(span)
        return span


class OTelTelemetry:
    """Adapter over an OTel tracer (resolved lazily)."""

    def __init__(self, tracer: Any) -> None:
        self._tracer = tracer

    def start_span(self, name: str, attributes: dict[str, Any] | None = None) -> TelemetrySpan:
        return self._tracer.start_span(name, attributes=attributes or {})  # type: ignore[no-any-return]


def get_telemetry(env: dict[str, str] | None = None) -> Telemetry:
    """Resolve the telemetry implementation.

    OTel is used only when explicitly enabled AND available; any failure to
    import falls back to the no-op implementation (PRD: OTel 关闭或 exporter
    故障时不影响任务).
    """
    environment = env if env is not None else dict(os.environ)
    if environment.get("PHENOPILOT_OTEL", "").strip().lower() not in {"1", "true", "yes"}:
        return NoopTelemetry()
    try:
        from opentelemetry import trace

        tracer = trace.get_tracer("phenopilot")
        return OTelTelemetry(tracer)
    except ImportError:
        return NoopTelemetry()


def span_attributes_for_run(*, run_id: str, session_id: str | None, status: str) -> dict[str, Any]:
    """Safe span attributes for a run: ids and status only."""
    return {
        "phenopilot.run_id": run_id,
        "phenopilot.session_id": session_id or "",
        "phenopilot.status": status,
    }


def span_attributes_for_tool(
    *, tool: str, status: str, duration_ms: float | None = None
) -> dict[str, Any]:
    """Safe span attributes for a tool call: no inputs, no outputs."""
    attributes: dict[str, Any] = {
        "phenopilot.tool": tool,
        "phenopilot.status": status,
    }
    if duration_ms is not None:
        attributes["phenopilot.duration_ms"] = duration_ms
    return attributes
