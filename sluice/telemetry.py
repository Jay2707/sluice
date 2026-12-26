"""Prometheus numbers and OpenTelemetry traces. Prompts and answers go into neither."""

import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import Counter, Gauge, Histogram

SECONDS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 300)

REQUESTS = Counter("sluice_requests", "Requests as the caller saw them", ["team", "model", "provider", "outcome"])
LATENCY = Histogram("sluice_request_seconds", "Whole request, as the caller saw it", ["model"], buckets=SECONDS)
FIRST = Histogram("sluice_first_token_seconds", "Until the first part of a streamed answer", ["model"], buckets=SECONDS)
OVERHEAD = Histogram(
    "sluice_overhead_seconds",
    "Time spent in the gateway itself before the first provider was called",
    buckets=(0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5),
)
ATTEMPTS = Counter("sluice_attempts", "Calls to providers", ["route", "result"])
FAILOVERS = Counter("sluice_failovers", "Answers given by a later provider in the list", ["model", "provider"])
REFUSED = Counter("sluice_refused", "Requests turned away by a budget or a rate limit", ["team", "reason"])
TOKENS = Counter("sluice_tokens", "Tokens as billed", ["team", "route", "kind"])
COST = Counter("sluice_cost_usd", "Cost in US dollars", ["team", "route"])
SPENT = Gauge("sluice_spent_usd", "Spent this month", ["team"])
BUDGET = Gauge("sluice_budget_usd", "Budget for the month", ["team"])
CIRCUIT = Gauge("sluice_circuit_open", "1 while a route is being skipped", ["route"])

tracer = trace.get_tracer("sluice")


def start_tracing() -> TracerProvider | None:
    """The exporter reads its settings from the standard OTEL_ variables. Without an address, nothing is sent."""
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return None
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    provider = TracerProvider(resource=Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", "sluice")}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return provider
