"""All over real sockets: the OpenAI client -> the gateway -> a stand-in provider, with a real Redis."""

import asyncio
import socket
import time

import openai
import pytest

from demo import provider


def text(stream) -> str:
    return "".join(c.choices[0].delta.content or "" for c in stream if c.choices)


# ---------------------------------------------------------------- answers


def test_an_openai_client_gets_an_answer_and_its_cost(gate):
    raw = gate.ask()
    answer = raw.parse()
    assert answer.choices[0].message.content.startswith("This answer")
    assert raw.headers["x-sluice-provider"] == "first" and "x-sluice-tried" not in raw.headers
    cost = (answer.usage.prompt_tokens * 2 + answer.usage.completion_tokens * 10) / 1e6
    assert float(raw.headers["x-sluice-cost-usd"]) == pytest.approx(cost, abs=1e-6)
    assert gate.usage()["spent_usd"] == pytest.approx(cost)
    assert gate.usage()["held_usd"] == 0


@pytest.mark.parametrize("model", ["paid", "claude"])
def test_streaming(gate, model):
    chunks = list(
        gate.client().chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
            stream_options={"include_usage": True},
        )
    )
    assert text(chunks).startswith("This answer comes from")
    assert chunks[-1].usage.completion_tokens > 5 and not chunks[-1].choices
    assert chunks[-2].choices[0].finish_reason == "stop"
    assert gate.usage()["spent_usd"] > 0 and gate.usage()["held_usd"] == 0


def test_usage_chunk_is_only_sent_when_asked_for(gate):
    chunks = list(
        gate.client().chat.completions.create(model="paid", messages=[{"role": "user", "content": "Hi"}], stream=True)
    )
    assert all(c.usage is None and c.choices for c in chunks)
    assert gate.usage()["spent_usd"] > 0


@pytest.mark.parametrize("stream", [False, True])
def test_claude_calls_a_tool_in_openais_format(gate, stream):
    tool = {"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {}}}}
    messages = [{"role": "user", "content": "Weather in Pune?"}]
    answer = gate.client().chat.completions.create(model="claude", messages=messages, tools=[tool], stream=stream)
    if stream:
        calls = [d for c in answer if c.choices for d in c.choices[0].delta.tool_calls or []]
        assert calls[0].id == "toolu_demo" and calls[0].function.name == "weather"
        arguments = "".join(c.function.arguments for c in calls)
    else:
        call = answer.choices[0].message.tool_calls[0]
        assert answer.choices[0].finish_reason == "tool_calls" and call.function.name == "weather"
        arguments = call.function.arguments
    assert arguments.replace(" ", "") == '{"city":"Pune"}'


# ---------------------------------------------------------------- failover


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("fault", "reason"),
    [("down", "http_500"), ("busy", "http_429"), ("overloaded", "http_529"), ("key", "http_401"), ("hang", "timeout")],
)
def test_the_caller_never_notices_a_failing_provider(gate, fault, reason, stream):
    provider.fault["first"] = fault
    raw = gate.ask(stream=stream)
    answer = raw.parse()
    words = text(answer) if stream else answer.choices[0].message.content
    assert words.startswith("This answer")
    assert raw.headers["x-sluice-provider"] == "second"
    assert raw.headers["x-sluice-tried"] == f"first/big: {reason}"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("model", ["smart", "claude"])
def test_a_provider_that_makes_no_sense(gate, model, stream):
    provider.fault.update(first="odd", second="odd")
    if model == "smart":
        assert gate.ask(stream=stream).headers["x-sluice-provider"] == "local"
    else:
        with pytest.raises(openai.InternalServerError) as error:
            gate.ask(model=model, stream=stream)
        assert error.value.code == "all_providers_failed"
    assert gate.usage()["held_usd"] == 0


def test_two_failing_providers(gate):
    provider.fault.update(first="down", second="overloaded")
    raw = gate.ask()
    assert raw.headers["x-sluice-provider"] == "local" and gate.usage()["spent_usd"] == 0


def test_all_failing(gate):
    provider.fault.update(first="down", second="down", local="down")
    with pytest.raises(openai.InternalServerError) as error:
        gate.ask()
    assert error.value.status_code == 503 and error.value.code == "all_providers_failed"
    assert int(error.value.response.headers["retry-after"]) >= 1
    assert "says down" not in error.value.response.text, "a provider's own message can hold details about the account"
    assert gate.usage()["held_usd"] == 0


def test_a_bad_request_is_not_tried_elsewhere(gate):
    provider.fault["first"] = "bad"
    with pytest.raises(openai.BadRequestError, match="first says bad"):
        gate.ask()
    assert "second" not in provider.seen
    assert gate.breakers["first/big"].failures == 0


@pytest.mark.parametrize("model", ["paid", "claude"])
def test_a_stream_that_breaks_half_way_ends_in_an_error_and_is_paid_for(gate, model):
    provider.fault.update(first="cut", second="cut")
    got = []
    with pytest.raises(openai.APIError, match="cut off"):
        for chunk in gate.client().chat.completions.create(
            model=model, stream=True, messages=[{"role": "user", "content": "Hi"}]
        ):
            got.append(chunk)
    assert text(got) == "This answer comes "
    usage = gate.usage()
    assert usage["spent_usd"] > 0 and usage["held_usd"] == 0


def test_a_failing_provider_is_left_alone_and_gets_another_chance(gate):
    provider.fault["first"] = "down"
    breaker = gate.breakers["first/big"]
    now = [1000.0]
    breaker.clock = lambda: now[0]
    for _ in range(8):
        gate.ask()
    assert len(provider.seen["first"]) == 5
    assert gate.ask().headers["x-sluice-tried"] == "first/big: skipped for now"

    now[0] += 31  # one request tests the provider, and it still fails
    gate.ask(), gate.ask()
    assert len(provider.seen["first"]) == 6

    now[0] += 31
    provider.fault["first"] = "ok"
    assert [gate.ask().headers["x-sluice-provider"] for _ in range(3)] == ["first"] * 3


def test_retry_after_is_respected(gate):
    provider.fault["first"] = "busy"  # says: come back in 7 seconds
    gate.ask()
    provider.fault["first"] = "ok"
    assert gate.ask().headers["x-sluice-provider"] == "second"
    assert 5 < gate.breakers["first/big"].closed_until - time.monotonic() <= 7


def test_a_provider_without_the_feature_is_passed_over(gate):
    provider.fault["first"] = "down"
    raw = gate.ask(n=2)
    assert raw.headers["x-sluice-provider"] == "local"
    with pytest.raises(openai.BadRequestError, match="No provider of this model supports n"):
        gate.ask(model="claude", n=2)


# ---------------------------------------------------------------- budgets and limits


async def test_parallel_requests_cannot_break_a_budget(gate):
    """Each may cost up to $0.001 and the budget is $0.01. All arrive before the first one is paid for."""
    provider.pace["seconds"] = 0.3
    client = gate.client("poor", openai.AsyncOpenAI)

    async def ask():
        try:
            await client.chat.completions.create(
                model="paid", max_tokens=95, messages=[{"role": "user", "content": "Hi"}]
            )
            return "ok"
        except openai.RateLimitError as error:
            return error.code

    results = await asyncio.gather(*(ask() for _ in range(100)))
    assert set(results) == {"ok", "insufficient_quota"}
    assert 5 <= results.count("ok") <= 10
    usage = gate.usage("poor")
    assert 0 < usage["spent_usd"] <= 0.01 and usage["held_usd"] == 0


def test_an_empty_budget_still_buys_the_free_model(gate):
    gate.ask(team="poor", max_tokens=50)
    spent = next(gate.redis.scan_iter("sluice:{poor}:spent:*"))
    gate.redis.set(spent, 10_000_000)  # the whole $0.01
    assert gate.ask(team="poor", max_tokens=50).headers["x-sluice-provider"] == "local"
    with pytest.raises(openai.RateLimitError) as error:
        gate.ask(model="paid", team="poor", max_tokens=50)
    assert error.value.code == "insufficient_quota"
    assert error.value.response.headers["x-should-retry"] == "false"


@pytest.mark.parametrize("stream", [False, True])
def test_an_answer_without_token_counts_is_not_free(gate, stream):
    provider.fault["first"] = "nobill"
    answer = gate.ask(model="paid", stream=stream).parse()
    if stream:
        text(answer)
    assert 0.0001 < gate.usage()["spent_usd"] < 0.001


def test_requests_per_minute(gate):
    for _ in range(3):
        gate.ask(team="slow")
    with pytest.raises(openai.RateLimitError) as error:
        gate.ask(team="slow")
    assert error.value.code == "rate_limit_exceeded"
    assert 18 <= int(error.value.response.headers["retry-after"]) <= 20
    assert gate.ask(team="roomy"), "the limit of one team must not touch another"

    bucket = "sluice:{slow}:requests"
    gate.redis.hincrby(bucket, "at", -21_000)  # 21 seconds pass: one request is back, not three
    gate.ask(team="slow")
    with pytest.raises(openai.RateLimitError):
        gate.ask(team="slow")


def test_tokens_per_minute(gate):
    long = [{"role": "user", "content": "word " * 300}]
    gate.ask(team="wordy", messages=long)  # about 500 of its 600
    with pytest.raises(openai.RateLimitError, match="600 tokens per minute"):
        gate.ask(team="wordy", messages=long)
    held = gate.usage("wordy")["held_usd"]
    assert held == 0, "a refused request must not take anything"


# ---------------------------------------------------------------- callers


def test_a_caller_who_hangs_up_still_pays_and_frees_the_provider(gate):
    provider.pace["seconds"] = 3
    stream = gate.client().chat.completions.create(
        model="paid", stream=True, messages=[{"role": "user", "content": "Hi"}]
    )
    next(stream), next(stream), next(stream)
    assert gate.usage()["held_usd"] > 0
    stream.close()
    for _ in range(100):
        if gate.usage()["held_usd"] == 0:
            break
        time.sleep(0.02)
    usage = gate.usage()
    assert usage["held_usd"] == 0 and usage["spent_usd"] > 0


def test_a_caller_who_leaves_before_the_first_word(gate):
    provider.pace["seconds"] = 0
    provider.fault.update(first="hang")
    host, port = gate.url.removeprefix("http://").split(":")
    body = b'{"model": "paid", "stream": true, "messages": [{"role": "user", "content": "Hi"}]}'
    head = "POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\nauthorization: Bearer roomy-key\r\n"
    head += f"content-length: {len(body)}\r\n\r\n"
    with socket.create_connection((host, int(port))) as s:
        s.sendall(head.encode() + body)
        time.sleep(0.1)
    time.sleep(0.7)
    assert gate.usage()["held_usd"] == 0


@pytest.mark.parametrize("header", [{}, {"authorization": "Bearer nope"}, {"authorization": "Basic roomy-key"}])
def test_no_answer_without_a_key(gate, header):
    for method, path in [("POST", "/v1/chat/completions"), ("GET", "/v1/models"), ("GET", "/v1/usage")]:
        assert gate.http.request(method, path, headers=header).status_code == 401
    assert not provider.seen


@pytest.mark.parametrize(
    ("body", "code"),
    [
        (b"{", "invalid_json"),
        (b"[]", "missing_model"),
        (b'{"model": "smart"}', "missing_messages"),
        (b'{"model": "smart", "messages": ["hi"]}', "invalid_message"),
        (b'{"model": "smart", "messages": [{"role": "user", "content": 5}]}', "unsupported_content"),
        (b'{"model": "smart", "messages": [{"role": "user", "content": [null]}]}', "unsupported_content"),
        (b'{"model": "smart", "messages": [{"role": "user", "content": "x"}], "max_tokens": -1}', "invalid_number"),
        (
            b'{"model": "smart", "messages": [{"role": "user", "content": "x"}], "service_tier": "fast"}',
            "unsupported_field",
        ),
        (
            b'{"model": "smart", "messages": [{"role": "user", "content": "x"}], "tools": [{"type": "web"}]}',
            "unsupported_tool",
        ),
        (b'{"model": "claude", "messages": [{"content": "x"}]}', "invalid_request"),
        (b'{"model": "smart", "messages": [{"role": "user", "content": "x"}], "stream_options": 1}', "invalid_type"),
    ],
)
def test_bad_requests_say_what_is_wrong(gate, body, code):
    answer = gate.http.post("/v1/chat/completions", content=body, headers={"authorization": "Bearer roomy-key"})
    assert answer.status_code == 400 and answer.json()["error"]["code"] == code
    assert gate.usage()["held_usd"] == 0


def test_unknown_model_and_huge_body(gate):
    with pytest.raises(openai.NotFoundError, match="smart, paid, claude"):
        gate.ask(model="gpt-9")
    answer = gate.http.post(
        "/v1/chat/completions", content=b" " * (21 * 1024 * 1024), headers={"authorization": "Bearer roomy-key"}
    )
    assert answer.status_code == 413


def test_without_redis_nothing_gets_through(gate):
    async def gone(*_, **__):
        from redis.exceptions import ConnectionError

        raise ConnectionError("gone")

    gate.app.state.gateway.limits._admit = gone
    with pytest.raises(openai.InternalServerError) as error:
        gate.ask()
    assert error.value.code == "limits_unavailable" and not provider.seen


# ---------------------------------------------------------------- numbers


@pytest.mark.parametrize("stream", [False, True])
def test_a_trace_shows_every_provider_that_was_tried(gate, spans, stream):
    provider.fault["first"] = "down"
    answer = gate.ask(stream=stream, extra_headers={"traceparent": f"00-{'a' * 32}-{'b' * 16}-01"}).parse()
    if stream:
        text(answer)
    time.sleep(0.05)  # the outer span ends just after the caller has the last byte
    # The stand-in provider runs in this process too, so its own traces are here as well, under other ids.
    in_callers_trace = [s for s in spans.get_finished_spans() if f"{s.context.trace_id:x}" == "a" * 32]
    first, second, whole = in_callers_trace
    assert first.parent.span_id == second.parent.span_id == whole.context.span_id
    assert first.attributes["error.type"] == "http_500" and not first.status.is_ok
    assert second.attributes["gen_ai.provider.name"] == "second"
    assert second.attributes["gen_ai.usage.output_tokens"] > 5
    assert whole.attributes["sluice.team"] == "roomy" and whole.attributes["sluice.outcome"] == "ok"
    assert whole.attributes["sluice.cost_usd"] > 0
    assert "Hello" not in str([s.to_json() for s in (first, second, whole)]), "no prompts in traces"


def test_metrics_and_health(gate):
    provider.fault["first"] = "down"
    gate.ask()
    page = gate.http.get("/metrics").text
    for line in (
        'sluice_failovers_total{model="smart",provider="second"}',
        'sluice_spent_usd{team="roomy"}',
        'sluice_attempts_total{result="http_500",route="first/big"}',
        'sluice_budget_usd{team="poor"} 0.01',
        'sluice_circuit_open{route="first/big"} 0.0',
    ):
        assert line in page
    assert gate.http.get("/healthz").json() == {"status": "ok"}
    assert [m.id for m in gate.client().models.list()] == ["smart", "paid", "claude"]
