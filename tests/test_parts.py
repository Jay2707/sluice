"""The parts that need no server: prices, the settings file, and OpenAI's format turned into Anthropic's."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from sluice.config import ConfigError, Prices, Route, Usage, load
from sluice.providers import BadRequest, Unsupported, to_anthropic

ROOT = Path(__file__).parent.parent


def test_cost():
    route = Route("p", "m", Prices(4, 20, 0.2), 100_000, Prices(8, 30, 0.4))
    assert route.cost(Usage(prompt=1000, completion=100)) == pytest.approx(0.006)
    assert route.cost(Usage(prompt=1000, cached=600, written=300, completion=0)) == pytest.approx(
        (100 * 4 + 300 * 4 * 1.25 + 600 * 0.2) / 1e6
    )
    assert route.cost(Usage(prompt=100_001)) == pytest.approx(100_001 * 8 / 1e6)
    assert route.most(1000, 100) >= route.cost(Usage(1000, written=1000, completion=100))


GOOD = """
[providers.a]
kind = "openai"
base_url = "http://a"
key_env = "A_KEY"
[providers.b]
kind = "openai"
base_url = "http://b"
[models.m]
routes = [
  { provider = "a", model = "x", input = 1, output = 2 },
  { provider = "b", model = "y", input = 0, output = 0 },
]
[teams.t]
sha256 = "DIGEST"
budget_usd = 5
requests_per_minute = 10
tokens_per_minute = 1000
""".replace("DIGEST", hashlib.sha256(b"k").hexdigest())


def read(tmp_path, text, env=()):
    (tmp_path / "s.toml").write_text(text)
    return load(tmp_path / "s.toml", dict(env))


def test_a_provider_without_its_key_is_off(tmp_path):
    config = read(tmp_path, GOOD)
    assert [r.name for r in config.models["m"]] == ["b/y"] and "A_KEY is not set" in config.warnings[0]
    config = read(tmp_path, GOOD, {"A_KEY": "very-secret"})
    assert [r.name for r in config.models["m"]] == ["a/x", "b/y"]
    assert "very-secret" not in repr(config)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('kind = "openai"\nbase_url = "http://b"', 'kind = "other"', "kind must be"),
        ('base_url = "http://b"', "", "missing base_url"),
        ('kind = "openai"\nbase_url = "http://b"', 'kind = "anthropic"', "missing key_env"),
        ("budget_usd = 5", "budget_usd = -5", "not negative"),
        ("budget_usd = 5", "budget = 5", "missing budget_usd"),
        ("requests_per_minute = 10", "requests_per_minute = 0", "would block the team"),
        ('provider = "b"', 'provider = "c"', "no provider 'c'"),
        ("input = 1", "inptu = 1", "missing input"),
        ('sha256 = "', 'sha256 = "zz', "python -m sluice key"),
        ("[teams.t]", "[teams.t", "s.toml"),
    ],
)
def test_mistakes_in_the_settings_are_named(tmp_path, old, new, message):
    assert old in GOOD
    with pytest.raises(ConfigError, match=message):
        read(tmp_path, GOOD.replace(old, new, 1))


@pytest.mark.parametrize("path", ["sluice.toml", "demo/sluice.toml"])
def test_the_settings_that_ship_are_valid(path):
    config = load(ROOT / path, {"OPENAI_API_KEY": "x", "ANTHROPIC_API_KEY": "x"})
    assert not config.warnings and {len(r) for r in config.models.values()} <= {2, 3}


def test_a_new_key_matches_its_hash():
    out = subprocess.run([sys.executable, "-m", "sluice", "key"], cwd=ROOT, capture_output=True, text=True).stdout
    key = next(w for w in out.split() if w.startswith("sluice-"))
    assert hashlib.sha256(key.encode()).hexdigest() in out


# ---------------------------------------------------------------- OpenAI -> Anthropic


def test_a_whole_conversation():
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}
    out = to_anthropic(
        {
            "messages": [
                {"role": "system", "content": "Be kind."},
                {"role": "developer", "content": [{"type": "text", "text": "Be brief."}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Look"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    ],
                },
                {"role": "assistant", "content": None, "tool_calls": [call, call | {"id": "c2"}]},
                {"role": "tool", "tool_call_id": "c1", "content": "one"},
                {"role": "tool", "tool_call_id": "c2", "content": "two"},
            ],
            "temperature": 0.3,
            "stop": "END",
            "reasoning_effort": "minimal",
            "tools": [{"type": "function", "function": {"name": "f", "description": "d", "strict": True}}],
            "parallel_tool_calls": False,
            "response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object"}}},
        },
        "claude",
        500,
    )
    assert out == {
        "model": "claude",
        "max_tokens": 500,
        "system": "Be kind.\n\nBe brief.",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "c1", "name": "f", "input": {"x": 1}},
                    {"type": "tool_use", "id": "c2", "name": "f", "input": {"x": 1}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "c1", "content": [{"type": "text", "text": "one"}]},
                    {"type": "tool_result", "tool_use_id": "c2", "content": [{"type": "text", "text": "two"}]},
                ],
            },
        ],
        "stop_sequences": ["END"],
        "tools": [
            {
                "name": "f",
                "description": "d",
                "strict": True,
                "input_schema": {"type": "object", "properties": {}},
            }
        ],
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}},
    }


HELLO = {"messages": [{"role": "user", "content": "hi"}]}
TOOLS = {"tools": [{"type": "function", "function": {"name": "f"}}]}


@pytest.mark.parametrize(
    "more",
    [{"n": 2}, {"logprobs": True}, {"response_format": {"type": "json_object"}}, TOOLS | {"tool_choice": "required"}],
)
def test_what_claude_has_no_equivalent_for(more):
    with pytest.raises(Unsupported):
        to_anthropic(HELLO | more, "claude", 10)


@pytest.mark.parametrize(
    "bad",
    [
        {"messages": [{"role": "tool", "content": "x"}]},
        {"messages": [{"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{"}}]}]},
        HELLO | {"tools": [{"type": "function"}]},
        HELLO | {"reasoning_effort": "huge"},
        HELLO | {"response_format": "json"},
    ],
)
def test_nonsense_is_a_bad_request_and_not_a_crash(bad):
    with pytest.raises(BadRequest):
        to_anthropic(bad, "claude", 10)
