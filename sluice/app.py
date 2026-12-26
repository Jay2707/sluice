"""The HTTP side: who is asking, are they allowed to, and what goes back."""

import asyncio
import hashlib
import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from opentelemetry import trace
from opentelemetry.trace import StatusCode
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.asyncio import Redis
from redis.exceptions import RedisError

from . import telemetry as t
from .config import Config, Team, load
from .limits import Limits, Refused
from .providers import BadRequest, ProviderError, Unsupported, usage_dict
from .router import AllFailed, Answer, Router

log = logging.getLogger("sluice")

LARGEST_BODY = 20 * 1024 * 1024
DEFAULT_MAX_TOKENS = 16_000  # thinking counts towards it, so a small default would cut answers off
IMAGE_TOKENS = 1_600

# Anything else is refused, because some settings are billed in ways a budget would not see (faster
# service tiers, web search, audio).
FIELDS = set(
    "model messages stream stream_options max_tokens max_completion_tokens temperature top_p n stop tools "
    "tool_choice parallel_tool_calls response_format reasoning_effort verbosity seed presence_penalty "
    "frequency_penalty logprobs top_logprobs logit_bias user metadata safety_identifier prompt_cache_key".split()
)


class Problem(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        self.status, self.code, self.message, self.headers = status, code, message, headers or {}

    def body(self) -> dict:
        kind = "invalid_request_error" if self.status < 429 else "sluice_error"
        return {"error": {"message": self.message, "type": kind, "param": None, "code": self.code}}


class JsonLog(logging.Formatter):
    def format(self, record):
        line = {"time": datetime.now(UTC).isoformat(timespec="milliseconds"), "level": record.levelname.lower()}
        line["message"] = record.getMessage()
        line |= {k: v for k, v in record.__dict__.items() if k not in _USUAL}
        if record.exc_info:
            line["exception"] = self.formatException(record.exc_info)
        return json.dumps(line, default=str)


_USUAL = set(logging.makeLogRecord({}).__dict__) | {"message", "taskName"}


# ---------------------------------------------------------------- reading a request


async def _read(request: Request) -> dict:
    raw = bytearray()
    async for part in request.stream():
        raw += part
        if len(raw) > LARGEST_BODY:
            raise Problem(413, "request_too_large", f"The request is larger than {LARGEST_BODY // 1024 // 1024} MB.")
    try:
        body = json.loads(raw)
    except ValueError as error:
        raise Problem(400, "invalid_json", "The request body is not valid JSON.") from error
    if not isinstance(body, dict) or not isinstance(body.get("model"), str):
        raise Problem(400, "missing_model", "Name a model.")
    if unknown := body.keys() - FIELDS:
        raise Problem(400, "unsupported_field", f"This gateway does not accept: {', '.join(sorted(unknown))}.")
    if not isinstance(body.get("messages"), list) or not body["messages"]:
        raise Problem(400, "missing_messages", "messages must be a list with at least one message.")
    for name in ("max_tokens", "max_completion_tokens", "n"):
        value = body.get(name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise Problem(400, "invalid_number", f"{name} must be a whole number above 0.")
    for name, kind in (("stream", bool), ("stream_options", dict), ("tools", list)):
        if body.get(name) is not None and not isinstance(body[name], kind):
            raise Problem(400, "invalid_type", f"{name} has the wrong type.")
    return body


def _estimate(body: dict) -> int:
    """Prompt tokens, on the high side: one for every three bytes, and a fixed amount for an image."""
    size = len(json.dumps([body.get("tools"), body.get("response_format")]))
    images = 0
    for message in body["messages"]:
        if not isinstance(message, dict):
            raise Problem(400, "invalid_message", "Every message must be an object.")
        content = message.get("content")
        size += 12 + len(json.dumps(message.get("tool_calls") or "", ensure_ascii=False).encode())
        for part in content if isinstance(content, list) else [{"type": "text", "text": content or ""}]:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "image_url":
                images += 1
            elif kind == "text" and isinstance(part.get("text"), str):
                size += len(part["text"].encode())
            else:
                raise Problem(400, "unsupported_content", "Messages can hold text and image_url parts.")
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise Problem(400, "unsupported_tool", "Only tools of type function are accepted.")
    return size // 3 + images * IMAGE_TOKENS


# ---------------------------------------------------------------- the gateway


class Gateway:
    def __init__(self, config: Config, redis: Redis):
        self.config, self.limits, self.router = config, Limits(redis), Router(config)
        self.settling: set[asyncio.Task] = set()

    async def close(self):
        await asyncio.gather(*self.settling)
        await self.router.close()
        await self.limits.redis.aclose()

    def team(self, request: Request) -> Team:
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        team = self.config.teams.get(hashlib.sha256(key.strip().encode()).hexdigest())
        if scheme.lower() != "bearer" or not team:
            raise Problem(401, "invalid_api_key", "Unknown key. Send your team's key as: Authorization: Bearer <key>")
        return team

    async def admit(self, team: Team, routes: list, prompt: int, completion: int):
        """Reserves what the dearest route could cost. When the budget has less left, dearer routes are dropped."""
        try:
            return routes, await self.limits.admit(team, max(r.most(prompt, completion) for r in routes), prompt)
        except Refused as refused:
            fits = [r for r in routes if r.most(prompt, completion) <= max(0, refused.amount)]
            if refused.reason != "budget" or not fits:
                raise
            return fits, await self.limits.admit(team, max(r.most(prompt, completion) for r in fits), prompt)

    async def chat(self, request: Request):
        started = time.perf_counter()
        team = self.team(request)
        body = await _read(request)
        routes = self.config.models.get(body["model"])
        if not routes:
            known = ", ".join(self.config.models)
            raise Problem(404, "model_not_found", f"There is no model {body['model']!r}. Available: {known}.")
        prompt = _estimate(body)
        max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or DEFAULT_MAX_TOKENS

        try:
            routes, hold = await self.admit(team, routes, prompt, max_tokens * (body.get("n") or 1))
        except Refused as refused:
            t.REFUSED.labels(team.name, refused.reason).inc()
            raise _refusal(team, refused) from refused

        span = trace.get_current_span()  # FastAPI's, which lasts until the last byte of the answer
        span.set_attributes(
            {"sluice.team": team.name, "sluice.model": body["model"], "sluice.stream": bool(body.get("stream"))}
        )
        ask = Asked(self, team, body, hold, span, started, Answer(prompt_estimate=prompt))
        t.OVERHEAD.observe(time.perf_counter() - started)
        try:
            await self.router.ask(body["model"], routes, body, max_tokens, ask.answer, span)
        except BaseException as error:
            problem = _problem(error)
            await ask.finish("caller_error" if problem.status < 500 else "failed")
            problem.headers["x-sluice-tried"] = _header(ask.answer.tried)
            if problem.status == 500:
                raise
            raise problem from error

        headers = {
            "x-request-id": ask.id,
            "x-sluice-provider": ask.answer.route.provider,
            "x-sluice-model": ask.answer.route.model,
        }
        if ask.answer.tried:
            headers["x-sluice-tried"] = _header(ask.answer.tried)
        if body.get("stream"):
            t.FIRST.labels(body["model"]).observe(time.perf_counter() - started)
            headers["cache-control"] = "no-cache"
            return EventStream(ask, headers)
        await ask.finish("ok")
        headers["x-sluice-cost-usd"] = f"{ask.answer.cost:.6f}"
        return JSONResponse(ask.answer.body, headers=headers)


class Asked:
    """One request that was let in. finish() has to run, whatever happens to it."""

    def __init__(self, gateway: Gateway, team: Team, body: dict, hold, span, started: float, answer: Answer):
        self.gateway, self.team, self.body, self.hold = gateway, team, body, hold
        self.span, self.started, self.answer = span, started, answer
        self.id = f"req_{uuid.uuid4().hex}"
        self.finished = False

    async def events(self):
        """The answer as server-sent events."""
        wants_usage = (self.body.get("stream_options") or {}).get("include_usage")
        last = {}
        try:
            async for chunk in self.answer.chunks:
                last = chunk
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            if wants_usage:
                usage = {**last, "choices": [], "usage": usage_dict(self.answer.usage)}
                yield f"data: {json.dumps(usage)}\n\n"
            await self.finish("ok")  # before the last line, because FastAPI ends the trace with it
            yield "data: [DONE]\n\n"
        except ProviderError as error:
            # Words of this answer are already with the caller. Another provider would start a different answer.
            await self.finish("cut_off")
            problem = Problem(502, "answer_cut_off", f"The answer was cut off ({error.reason}). Please ask again.")
            yield f"data: {json.dumps(problem.body())}\n\n"

    async def finish(self, outcome: str):
        """Runs as its own task, so that a caller who hangs up cannot stop the bill from being written."""
        if self.finished:
            return
        self.finished = True
        task = asyncio.create_task(self._finish(outcome))
        self.gateway.settling.add(task)
        task.add_done_callback(self.gateway.settling.discard)
        await asyncio.shield(task)

    async def _finish(self, outcome: str):
        answer, team, model = self.answer, self.team.name, self.body["model"]
        seconds, usage = time.perf_counter() - self.started, answer.usage
        route = answer.route.name if answer.route else "none"
        t.REQUESTS.labels(team, model, answer.route.provider if answer.route else "none", outcome).inc()
        t.LATENCY.labels(model).observe(seconds)
        if answer.route:
            t.TOKENS.labels(team, route, "prompt").inc(usage.prompt)
            t.TOKENS.labels(team, route, "completion").inc(usage.completion)
            t.COST.labels(team, route).inc(answer.cost)
        self.span.set_attributes(
            {"sluice.outcome": outcome, "sluice.cost_usd": answer.cost, "sluice.tried": answer.tried}
        )
        if outcome in ("failed", "cut_off"):
            self.span.set_status(StatusCode.ERROR, outcome)
        fields = {
            "request_id": self.id,
            "trace_id": f"{self.span.get_span_context().trace_id:032x}",  # zeros while tracing is off
            "team": team,
            "model": model,
            "route": route,
            "outcome": outcome,
            "tried": answer.tried,
            "prompt_tokens": usage.prompt,
            "completion_tokens": usage.completion,
            "cost_usd": round(answer.cost, 9),
            "seconds": round(seconds, 4),
        }
        try:
            await self.gateway.limits.settle(self.hold, answer.cost, usage.prompt + usage.completion)
        except RedisError:
            log.exception("could not write a cost to the budget", extra=fields)
        log.info("request", extra=fields)


class EventStream(StreamingResponse):
    """Settles the bill after the stream, also when the caller hangs up before or during it."""

    def __init__(self, ask: Asked, headers: dict):
        super().__init__(ask.events(), media_type="text/event-stream", headers=headers)
        self.ask = ask

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.body_iterator.aclose()
            await self.ask.answer.source.aclose()
            await self.ask.finish("caller_left")  # does nothing after a proper end


def _header(tried: list[str]) -> str:
    return "; ".join(tried).encode("ascii", "replace").decode()


def _refusal(team: Team, refused: Refused) -> Problem:
    if refused.reason == "budget":
        message = (
            f"Team {team.name} has ${max(0, refused.amount):.4f} left of its ${team.budget_usd:g} for this month, "
            "less than this request could cost. A lower max_tokens may fit."
        )
        # What OpenAI answers in this case. The second header keeps its client from trying again.
        return Problem(429, "insufficient_quota", message, {"x-should-retry": "false"})
    limit = team.requests_per_minute if refused.reason == "requests" else team.tokens_per_minute
    seconds = max(1, -int(-refused.amount // 1))
    message = f"Team {team.name} is over its limit of {limit} {refused.reason} per minute. Try again in {seconds} s."
    return Problem(429, "rate_limit_exceeded", message, {"retry-after": str(seconds)})


def _problem(error: BaseException) -> Problem:
    match error:
        case ProviderError():  # only a request that the provider itself called wrong gets here
            return Problem(error.status, "invalid_request", error.message)
        case BadRequest():
            return Problem(400, "invalid_request", str(error))
        case Unsupported():
            return Problem(400, "unsupported", f"No provider of this model supports {error}.")
        case AllFailed():
            headers = {"retry-after": str(error.retry_after)}
            return Problem(503, "all_providers_failed", "No provider could answer. Please try again soon.", headers)
    return Problem(500, "internal_error", "Something went wrong in the gateway.")


def create_app(config: Config | None = None, redis_url: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal config
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLog())
        log.handlers, log.level, log.propagate = [handler], logging.INFO, False
        config = config or load(os.environ.get("SLUICE_CONFIG", "sluice.toml"))
        for warning in config.warnings:
            log.warning(warning)
        tracing = t.start_tracing()
        url = redis_url or os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        redis = Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)
        app.state.gateway = Gateway(config, redis)
        yield
        await app.state.gateway.close()
        if tracing:
            tracing.shutdown()

    app = FastAPI(
        title="Sluice",
        lifespan=lifespan,
        openapi_url=None,
        telemetry={"operation_spans": False, "exclude": lambda scope: not scope.get("path", "").startswith("/v1/")},
    )

    @app.exception_handler(Problem)
    async def problem(_, error: Problem):
        return JSONResponse(error.body(), error.status, error.headers)

    @app.exception_handler(RedisError)
    async def no_redis(_, error: RedisError):
        # Without Redis nobody knows what is left of a budget, so nothing is let through.
        log.error("redis is not reachable", extra={"detail": str(error)})
        return JSONResponse(Problem(503, "limits_unavailable", "Budgets cannot be checked right now.").body(), 503)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await request.app.state.gateway.chat(request)

    @app.get("/v1/models")
    async def models(request: Request):
        gateway = request.app.state.gateway
        gateway.team(request)
        return {
            "object": "list",
            "data": [{"id": m, "object": "model", "created": 0, "owned_by": "sluice"} for m in gateway.config.models],
        }

    @app.get("/v1/usage")
    async def usage(request: Request):
        gateway = request.app.state.gateway
        team = gateway.team(request)
        spent, held = await gateway.limits.state(team)
        return {
            "team": team.name,
            "month": f"{datetime.now(UTC):%Y-%m}",
            "budget_usd": team.budget_usd,
            "spent_usd": spent,
            "held_usd": held,
            "requests_per_minute": team.requests_per_minute,
            "tokens_per_minute": team.tokens_per_minute,
        }

    @app.get("/healthz")
    async def healthz(request: Request):
        await request.app.state.gateway.limits.redis.ping()
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics(request: Request):
        gateway = request.app.state.gateway
        for team in gateway.config.teams.values():
            spent, _ = await gateway.limits.state(team)
            t.SPENT.labels(team.name).set(spent)
            t.BUDGET.labels(team.name).set(team.budget_usd)
        for route, breaker in gateway.router.breakers.items():
            t.CIRCUIT.labels(route).set(breaker.open)
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
