"""Picks the provider: the first one in the list that is healthy, then the next one if it fails."""

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from opentelemetry import trace
from opentelemetry.trace import SpanKind, StatusCode

from .config import Config, Route, Usage
from .providers import KINDS, ProviderError, Unsupported
from .telemetry import ATTEMPTS, FAILOVERS, tracer

log = logging.getLogger("sluice")


class Breaker:
    """Stops calling a route that keeps failing, and lets one request through now and then to see if it is back.

    shortcut: each copy of the gateway learns this by itself, share it through Redis if you run dozens.
    """

    FAILURES = 5
    COOLDOWN = 30
    LONGEST = 300

    def __init__(self, clock=time.monotonic):
        self.clock, self.failures, self.closed_until = clock, 0, 0.0

    @property
    def open(self) -> bool:
        return self.clock() < self.closed_until

    def allow(self) -> bool:
        if self.open:
            return False
        if self.failures >= self.FAILURES:  # this request is the test; the others keep waiting for its result
            self.closed_until = self.clock() + self.COOLDOWN
        return True

    def success(self):
        self.failures, self.closed_until = 0, 0.0

    def failure(self, retry_after: float | None = None):
        self.failures += 1
        if retry_after:  # the provider said when to come back
            self.closed_until = self.clock() + min(retry_after, self.LONGEST)
        elif self.failures >= self.FAILURES:
            self.closed_until = self.clock() + self.COOLDOWN


class AllFailed(Exception):
    def __init__(self, tried: list[str], retry_after: int):
        self.tried, self.retry_after = tried, retry_after


@dataclass
class Answer:
    """What came back, and what it cost so far. For a stream, `cost` is final once `chunks` has ended."""

    route: Route | None = None
    tried: list[str] = field(default_factory=list)  # "openai/gpt: timeout"
    body: dict | None = None
    chunks: AsyncIterator[dict] | None = None
    source: AsyncIterator[dict] | None = None  # what has to be closed when nobody reads `chunks` to its end
    prompt_estimate: int = 0
    usage: Usage = field(default_factory=Usage)
    cost: float = 0.0


class Router:
    def __init__(self, config: Config):
        self.providers = {name: KINDS[p.kind](p) for name, p in config.providers.items()}
        self.breakers = {route.name: Breaker() for routes in config.models.values() for route in routes}
        for route in self.breakers:  # Prometheus misses the first failures of a counter that starts with them
            for result in ("ok", "skipped", "timeout", "unreachable", "http_429", "http_500", "http_503", "http_529"):
                ATTEMPTS.labels(route, result)

    async def close(self):
        for provider in self.providers.values():
            await provider.close()

    async def ask(self, model: str, routes: list[Route], body: dict, max_tokens: int, answer: Answer, parent) -> None:
        """Fills `answer` from the first route that works.

        A stream counts as working once its first word is here. Up to then a failure is invisible to the caller.
        """
        unsupported = None
        for route in routes:
            breaker, provider = self.breakers[route.name], self.providers[route.provider]
            try:
                request = provider.translate(body, route.model, max_tokens)
            except Unsupported as error:
                unsupported = error
                answer.tried.append(f"{route.name}: no support for {error}")
                continue
            if not breaker.allow():
                answer.tried.append(f"{route.name}: skipped for now")
                ATTEMPTS.labels(route.name, "skipped").inc()
                continue
            span = tracer.start_span(
                f"chat {route.model}",
                trace.set_span_in_context(parent),
                SpanKind.CLIENT,
                {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.provider.name": route.provider,
                    "gen_ai.request.model": route.model,
                    "gen_ai.request.max_tokens": max_tokens,
                },
            )
            answer.route = route
            try:
                if body.get("stream"):
                    answer.source = self._stream(provider.stream(request), route, breaker, span, answer)
                    answer.chunks = await _ready(answer.source)
                else:
                    answer.body, usage = await provider.complete(request)
                    if not usage.prompt:
                        usage = _unbilled(usage, len(str(answer.body["choices"])), answer.prompt_estimate)
                    self._worked(route, breaker, span, answer, usage)
            except Exception as problem:
                error = _as_provider_error(problem)
                if not body.get("stream"):  # a stream has done this itself
                    self._failed(route, breaker, span, answer, error)
                if error.callers_fault:
                    raise error from problem
                answer.tried.append(f"{route.name}: {error.reason}")
                continue
            if answer.tried:
                FAILOVERS.labels(model, route.provider).inc()
            return
        answer.route = None
        if unsupported and all("no support" in line for line in answer.tried):
            raise unsupported
        waits = [self.breakers[r.name].closed_until - self.breakers[r.name].clock() for r in routes]
        raise AllFailed(answer.tried, max(1, round(min(waits))))

    async def _stream(self, chunks, route: Route, breaker: Breaker, span, answer: Answer) -> AsyncIterator[dict]:
        usage, written = Usage(), 0
        finished = False
        try:
            async for chunk, reported in chunks:
                usage = reported or usage
                if chunk:
                    written += _length(chunk)
                    yield chunk
            finished = True
            if not usage.prompt:
                usage = _unbilled(usage, written, answer.prompt_estimate)
            self._worked(route, breaker, span, answer, usage)
        except Exception as problem:
            finished = True
            error = _as_provider_error(problem)
            if written or usage.prompt:
                error.usage = _unbilled(usage, written, answer.prompt_estimate)
            self._failed(route, breaker, span, answer, error)
            raise error from problem
        finally:
            if not finished:  # the caller hung up: what was written so far is still paid for
                ATTEMPTS.labels(route.name, "caller_left").inc()
                self._count(route, span, answer, _unbilled(usage, written, answer.prompt_estimate))
                span.end()
            await chunks.aclose()

    def _count(self, route: Route, span, answer: Answer, usage: Usage):
        answer.usage = usage
        answer.cost += route.cost(usage)
        span.set_attributes({"gen_ai.usage.input_tokens": usage.prompt, "gen_ai.usage.output_tokens": usage.completion})

    def _worked(self, route: Route, breaker: Breaker, span, answer: Answer, usage: Usage):
        breaker.success()
        ATTEMPTS.labels(route.name, "ok").inc()
        self._count(route, span, answer, usage)
        span.end()

    def _failed(self, route: Route, breaker: Breaker, span, answer: Answer, error: ProviderError):
        # A provider that rejects a bad request is a provider that works.
        if error.callers_fault:
            breaker.success()
        else:
            breaker.failure(error.retry_after)
            log.warning("provider failed", extra={"route": route.name, "reason": error.reason, "detail": error.message})
        ATTEMPTS.labels(route.name, error.reason).inc()
        self._count(route, span, answer, error.usage)
        span.set_status(StatusCode.ERROR, error.reason)
        span.set_attribute("error.type", error.reason)
        span.end()


def _as_provider_error(problem: Exception) -> ProviderError:
    """One provider sending something unexpected must not take the others down with it."""
    if isinstance(problem, ProviderError):
        return problem
    log.error("unexpected error while asking a provider", exc_info=problem)
    return ProviderError("internal_error", repr(problem))


def _length(chunk: dict) -> int:
    """How many bytes of answer a chunk carries."""
    length = 0
    for choice in chunk["choices"]:
        delta = choice.get("delta") or {}
        for text in (delta.get("content"), delta.get("refusal"), delta.get("reasoning")):
            length += len((text or "").encode())
        for call in delta.get("tool_calls") or []:
            length += len(((call.get("function") or {}).get("arguments") or "").encode()) + 1
    return length


def _unbilled(usage: Usage, written: int, prompt_estimate: int) -> Usage:
    """For an answer without its bill, such as a stream that was cut off: roughly one token for every three bytes."""
    completion = max(usage.completion, -(-written // 3))
    return Usage(usage.prompt or prompt_estimate, usage.cached, usage.written, completion)


async def _ready(chunks: AsyncIterator[dict]) -> AsyncIterator[dict]:
    """Waits for the first chunk that says something, then hands over a stream that starts from the beginning."""
    waiting = []
    async for chunk in chunks:
        waiting.append(chunk)
        if _length(chunk) or any(choice.get("finish_reason") for choice in chunk["choices"]):
            break

    async def everything():
        for chunk in waiting:
            yield chunk
        async for chunk in chunks:
            yield chunk

    return everything()
