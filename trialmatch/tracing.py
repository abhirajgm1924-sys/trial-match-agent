"""Tracing with OpenTelemetry: every agent step and model call becomes a timed "span".

Spans are written as one JSON object per line to data/traces/<run>.jsonl, so they can be
read without any extra service; scripts.trace_report turns them into cost and latency
numbers. Swapping the file exporter for an OTLP exporter sends the same spans to Azure
Monitor, Jaeger, Langfuse or any other OpenTelemetry backend, with no code changes.

Without setup_tracing() OpenTelemetry is a no-op, so tests and imports stay fast.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from trialmatch.config import DATA_DIR

TRACE_DIR = DATA_DIR / "traces"
tracer = trace.get_tracer("trialmatch")


class JsonlSpanExporter(SpanExporter):
    """Append finished spans to a JSON-lines file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self.path.open("a", encoding="utf-8") as f:
            for span in spans:
                f.write(json.dumps(span_record(span), default=str) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def span_record(span: ReadableSpan) -> dict:
    ctx = span.get_span_context()
    return {
        "name": span.name,
        "trace_id": f"{ctx.trace_id:032x}",
        "span_id": f"{ctx.span_id:016x}",
        "parent_id": f"{span.parent.span_id:016x}" if span.parent else None,
        "start": span.start_time,
        "duration_ms": round((span.end_time - span.start_time) / 1e6, 1),
        "status": span.status.status_code.name,
        "attributes": dict(span.attributes or {}),
    }


_configured: Path | None = None


def setup_tracing(run_name: str, directory: Path = TRACE_DIR) -> Path:
    """Start writing spans for this process to <directory>/<run_name>_<time>.jsonl."""
    global _configured
    if _configured is not None:
        return _configured
    path = directory / f"{run_name}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    provider = TracerProvider(resource=Resource.create({"service.name": "trial-match-agent"}))
    provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(path)))
    trace.set_tracer_provider(provider)
    _configured = path
    return path


def set_attributes(**attributes) -> None:
    """Add attributes to the current span, skipping None (OpenTelemetry rejects None)."""
    span = trace.get_current_span()
    for key, value in attributes.items():
        if value is not None:
            span.set_attribute(key, value)
