import hashlib
import shutil
import socket
import subprocess
import threading
import time

import httpx2 as httpx
import openai
import pytest
import redis
import uvicorn
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from demo import provider
from sluice.app import create_app
from sluice.config import load

CONFIG = """
[providers.first]
kind = "openai"
base_url = "{fake}/first/v1"
timeout = 0.5

[providers.second]
kind = "anthropic"
base_url = "{fake}/second"
key_env = "SECOND_KEY"
timeout = 0.5

[providers.local]
kind = "openai"
base_url = "{fake}/local/v1"
timeout = 0.5

[models.smart]
routes = [
  {{ provider = "first", model = "big", input = 2, cached = 0.1, output = 10 }},
  {{ provider = "second", model = "claude", input = 4, cached = 0.2, output = 20 }},
  {{ provider = "local", model = "small", input = 0, output = 0 }},
]

[models.paid]
routes = [{{ provider = "first", model = "big", input = 2, output = 10 }}]

[models.claude]
routes = [{{ provider = "second", model = "claude", input = 4, output = 20 }}]
"""
TEAM = """
[teams.{name}]
sha256 = "{digest}"
budget_usd = {budget}
requests_per_minute = {rpm}
tokens_per_minute = {tpm}
"""


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(app) -> tuple[uvicorn.Server, threading.Thread, str]:
    port = _port()
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error", timeout_graceful_shutdown=1))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        assert thread.is_alive(), "the server did not start"
        time.sleep(0.01)
    return server, thread, f"http://127.0.0.1:{port}"


@pytest.fixture(scope="session")
def redis_url():
    binary = shutil.which("redis-server") or pytest.exit("the tests need redis-server on the PATH", 1)
    port = _port()
    process = subprocess.Popen([binary, "--port", str(port), "--save", "", "--appendonly", "no"], stdout=-3)
    client = redis.Redis(port=port)
    for _ in range(200):
        try:
            client.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.02)
    yield f"redis://127.0.0.1:{port}/0"
    process.terminate()
    process.wait()


@pytest.fixture(scope="session")
def fake():
    server, thread, url = _serve(provider.app)
    yield url
    server.should_exit = True
    thread.join()


class Gate:
    """A running gateway, and an ordinary OpenAI client for each of its teams."""

    def __init__(self, url: str, redis_url: str, app):
        self.url, self.app = url, app
        self.redis = redis.Redis.from_url(redis_url, decode_responses=True)
        self.http = httpx.Client(base_url=url, timeout=20)

    def client(self, team="roomy", kind=openai.OpenAI):
        return kind(api_key=f"{team}-key", base_url=f"{self.url}/v1", max_retries=0)

    def ask(self, model="smart", team="roomy", **more):
        messages = more.pop("messages", [{"role": "user", "content": "Hello"}])
        return self.client(team).chat.completions.with_raw_response.create(model=model, messages=messages, **more)

    def usage(self, team="roomy") -> dict:
        return self.http.get("/v1/usage", headers={"authorization": f"Bearer {team}-key"}).json()

    @property
    def breakers(self):
        return self.app.state.gateway.router.breakers


@pytest.fixture(scope="session")
def exporter():
    memory, tracing = InMemorySpanExporter(), TracerProvider()
    tracing.add_span_processor(SimpleSpanProcessor(memory))
    trace.set_tracer_provider(tracing)
    return memory


@pytest.fixture
def spans(exporter):
    exporter.clear()
    return exporter


@pytest.fixture
def gate(redis_url, fake, tmp_path):
    provider.fault.clear()
    provider.seen.clear()
    provider.pace["seconds"] = 0
    redis.Redis.from_url(redis_url).flushdb()
    teams = {"roomy": (100, 10_000, 10_000_000), "poor": (0.01, 10_000, 10_000_000), "slow": (100, 3, 10_000_000)}
    teams["wordy"] = (100, 10_000, 600)
    text = CONFIG.format(fake=fake)
    for name, (budget, rpm, tpm) in teams.items():
        digest = hashlib.sha256(f"{name}-key".encode()).hexdigest()
        text += TEAM.format(name=name, digest=digest, budget=budget, rpm=rpm, tpm=tpm)
    path = tmp_path / "sluice.toml"
    path.write_text(text)
    app = create_app(load(path, {"SECOND_KEY": "x"}), redis_url)
    server, thread, url = _serve(app)
    yield Gate(url, redis_url, app)
    server.should_exit = True
    thread.join()
