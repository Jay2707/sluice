# Sluice

One gate for every LLM call your teams make. Apps talk to Sluice as if it were OpenAI. Behind it, Sluice picks the provider, moves to the next one when a provider fails, and keeps every team within its budget and its limits.

![Grafana dashboard during the demo: when OpenAI fails, Claude and Ollama take over and callers still get their answers](docs/dashboard.png)

*Five and a half minutes of the demo, with stand-in providers that fail on a schedule: OpenAI is down, then too busy, then silent while Claude is overloaded as well. 96 calls to providers failed. All 3,351 requests that were let in got an answer, 1,611 of them from a provider further down the list.*

## Try it

Needs Docker. No keys, no cost: the demo brings its own stand-in providers, four busy teams and an outage every minute or so.

```bash
docker compose -f compose.yaml -f compose.demo.yaml up --build
```

Open the dashboard at http://localhost:3000 and the traces at http://localhost:16686. To break something yourself:

```bash
curl -X POST localhost:9000/openai/fault/down     # or busy, overloaded, key, hang, cut, odd, ok
```

## Use it

1. Copy `.env.example` to `.env` and fill in the keys you have. A provider without a key is left out.
2. Make a key for a team with `docker compose run --rm gateway python -m sluice key`, and put its hash into `sluice.toml` with a budget and limits.
3. `docker compose up --build`

Any OpenAI client works. Only the address, the key and the model name change:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="<the team's key>")
answer = client.chat.completions.create(model="smart", messages=[{"role": "user", "content": "Hello"}])
```

`smart` is a name from `sluice.toml`, which lists the providers to try in order:

```toml
[models.smart]
routes = [
  { provider = "openai", model = "gpt-6.2-sol", input = 2, cached = 0.1, output = 10 },
  { provider = "anthropic", model = "claude-opus-5-6", input = 4, cached = 0.2, output = 20 },
  { provider = "ollama", model = "qwen3:8b", input = 0, output = 0 },
]
```

Prices are dollars per million tokens. The ones in the file are from December 2026: check them before you rely on a budget.

## What happens to a request

```mermaid
flowchart LR
    app[App] --> key{Key} --> limits{"Budget and limits<br>(one atomic step in Redis)"} --> first[OpenAI]
    first -- fails --> second[Anthropic]
    second -- fails --> third[Ollama]
    limits -- over --> no[429, and why]
```

**Failover.** A provider that is down, busy, too slow, or rejects the gateway's own key is passed over. After five failures in a row it is skipped for 30 seconds, then a single request tests whether it is back. When a provider says how long to wait, that is respected.

- In a stream, failover works until the first word is out. After that a second provider would write a different answer, so the caller gets an error instead.
- A request that a provider calls invalid goes back to the caller. It would be invalid elsewhere too.
- When Claude declines to answer, that is an answer (`finish_reason: "content_filter"`). Sluice does not ask other providers until one says yes.

**Budgets.** Before a call, the most it can cost is set aside; afterwards the real cost replaces it. That way requests that run at the same time cannot overspend together. When too little is left for the dearer providers, a cheaper or free one further down the list still answers.

**Rate limits.** Two token buckets for each team: requests per minute and tokens per minute. The length of an answer is not known in advance, so a long one leaves the bucket in debt and the next request waits longer.

Every answer says who gave it and what was tried: `x-sluice-provider`, `x-sluice-model`, `x-sluice-tried`, and `x-sluice-cost-usd` when it is not a stream. `GET /v1/usage` shows a team what it has spent.

## What you can see

- **Prometheus** (`/metrics`): requests, failed provider calls, failovers, refusals, tokens, cost, waiting times, budgets and skipped routes.
- **Grafana**: the dashboard above, ready when the stack starts.
- **OpenTelemetry**: a trace for every request with each provider that was tried, as part of the caller's own trace if there is one.

![A trace in Jaeger: OpenAI fails, then Claude answers](docs/trace.png)

Prompts and answers are never logged, traced or stored.

## Measured

One gateway process on a 2.1 GHz Xeon, with provider, Redis and load generator on the same machine, tracing off:

| | |
|---|---|
| Added to each request | about 2 ms (median 2.2 ms through the gateway, 0.2 ms without it) |
| Most requests per second | about 935, with 50 at a time |

A real model takes hundreds of times longer than that to answer. For more requests, run more copies: they share budgets and limits through Redis.

## Good to know

- **Only tested with stand-ins and Ollama.** Failover to a real model on Ollama was tested. The OpenAI and Anthropic paths were tested against stand-ins that speak their protocols, not with real keys.
- `temperature` and other sampling settings are dropped for Claude, which no longer accepts them. A request that needs something Claude has no equivalent for (`n`, `logprobs`, a forced `tool_choice`, JSON mode without a schema) skips it.
- Fields that a budget cannot price, such as faster service tiers, web search and audio, are refused.
- Without `max_tokens` a request may write 16,000 tokens, and that much is set aside. Set it lower to fit more requests into a small budget.
- Tokens in a prompt are estimated until the provider reports them. Only then is the cost exact, so a budget can be off by the difference for requests that are still running.
- Without Redis nothing is let through, because nobody would know what is left of a budget.
- Each copy of the gateway finds out by itself that a provider is failing. Budgets and limits are shared.
- `/metrics` needs no key. Let an HTTPS proxy pass on `/v1` and nothing else.

## Code

```
sluice/app.py         HTTP: keys, checks, answers, what is written down
sluice/router.py      Failover and the circuit breaker
sluice/limits.py      Budgets and token buckets (Lua in Redis)
sluice/providers.py   OpenAI's and Anthropic's protocols
sluice/config.py      sluice.toml and prices
sluice/telemetry.py   Metrics and traces
demo/                 Stand-in providers and traffic
```

The tests run the real thing over real sockets: OpenAI's client, the gateway, a real Redis, and providers that break in nine ways. They need [uv](https://docs.astral.sh/uv/) and `redis-server`.

```bash
uv run pytest
```

## Licence

[MIT](LICENSE)
