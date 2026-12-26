"""Reads sluice.toml. A mistake in it stops the start-up instead of surfacing in a request."""

import os
import tomllib
from dataclasses import dataclass, field

CACHE_WRITE = 1.25  # OpenAI and Anthropic both bill prompt tokens written to their cache at 1.25x


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Usage:
    prompt: int = 0  # everything the model read, cached tokens included
    cached: int = 0
    written: int = 0
    completion: int = 0


@dataclass(frozen=True)
class Prices:
    """US dollars per million tokens."""

    input: float = 0
    output: float = 0
    cached: float | None = None  # reading from the provider's cache; the input price when left out


@dataclass(frozen=True)
class Route:
    provider: str
    model: str
    prices: Prices
    long_from: int | None = None  # prompts longer than this many tokens cost long_prices
    long_prices: Prices | None = None

    @property
    def name(self) -> str:
        return f"{self.provider}/{self.model}"

    def _prices(self, prompt_tokens: int) -> Prices:
        return self.long_prices if self.long_from and prompt_tokens > self.long_from else self.prices

    def cost(self, usage: Usage) -> float:
        p = self._prices(usage.prompt)
        cached = p.input if p.cached is None else p.cached
        plain = usage.prompt - usage.cached - usage.written
        return (
            plain * p.input
            + usage.written * p.input * CACHE_WRITE
            + usage.cached * cached
            + usage.completion * p.output
        ) / 1e6

    def most(self, prompt_tokens: int, completion_tokens: int) -> float:
        """The most a request of this size can cost here."""
        return self.cost(Usage(prompt_tokens, written=prompt_tokens, completion=completion_tokens))


@dataclass(frozen=True)
class Provider:
    name: str
    kind: str
    base_url: str | None
    key: str | None = field(repr=False)
    timeout: float = 60  # seconds without a byte from the provider before giving up on it


@dataclass(frozen=True)
class Team:
    name: str
    budget_usd: float
    requests_per_minute: int
    tokens_per_minute: int


@dataclass(frozen=True)
class Config:
    providers: dict[str, Provider]
    models: dict[str, list[Route]]
    teams: dict[str, Team]  # by the SHA-256 of the team's key
    warnings: list[str]


def _table(where: str, given: dict, required: set[str], optional: set[str] = frozenset()) -> dict:
    if missing := required - given.keys():
        raise ConfigError(f"{where}: missing {', '.join(sorted(missing))}")
    if unknown := given.keys() - required - optional:
        raise ConfigError(f"{where}: unknown setting {', '.join(sorted(unknown))}")
    return given


def _amount(where: str, value, kind=(int, float)):
    if isinstance(value, bool) or not isinstance(value, kind) or value < 0:
        raise ConfigError(f"{where} must be a number that is not negative, not {value!r}")
    return value


def _prices(where: str, given: dict) -> Prices:
    return Prices(**{k: _amount(f"{where}.{k}", given[k]) for k in ("input", "output", "cached") if k in given})


def load(path: str, env=os.environ) -> Config:
    try:
        with open(path, "rb") as file:
            raw = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"{path}: {error}") from error
    _table(path, raw, {"providers", "models", "teams"})

    providers, warnings, off = {}, [], set()
    for name, given in raw["providers"].items():
        where = f"providers.{name}"
        _table(where, given, {"kind"}, {"base_url", "key_env", "timeout"})
        if given["kind"] not in ("openai", "anthropic"):
            raise ConfigError(f'{where}.kind must be "openai" (also for Ollama) or "anthropic"')
        if given["kind"] == "openai" and "base_url" not in given:
            raise ConfigError(f"{where}: missing base_url")
        if given["kind"] == "anthropic" and "key_env" not in given:
            raise ConfigError(f"{where}: missing key_env")
        key = env.get(given["key_env"]) if "key_env" in given else None
        if "key_env" in given and not key:
            warnings.append(f"{given['key_env']} is not set, so {name} is off")
            off.add(name)
            continue
        timeout = _amount(f"{where}.timeout", given.get("timeout", 60))
        providers[name] = Provider(name, given["kind"], given.get("base_url"), key, timeout)

    models = {}
    for name, given in raw["models"].items():
        _table(f"models.{name}", given, {"routes"})
        routes = []
        for number, route in enumerate(given["routes"], 1):
            where = f"models.{name}, route {number}"
            _table(where, route, {"provider", "model", "input", "output"}, {"cached", "long"})
            if route["provider"] in off:
                continue
            if route["provider"] not in providers:
                raise ConfigError(f"{where}: there is no provider {route['provider']!r}")
            long = route.get("long")
            if long:
                _table(f"{where}.long", long, {"from", "input", "output"}, {"cached"})
            routes.append(
                Route(
                    route["provider"],
                    route["model"],
                    _prices(where, route),
                    long and _amount(f"{where}.long.from", long["from"], int),
                    long and _prices(f"{where}.long", long),
                )
            )
        if not routes:
            raise ConfigError(f"models.{name}: none of its providers is on. {'; '.join(warnings)}")
        models[name] = routes

    teams = {}
    for name, given in raw["teams"].items():
        where = f"teams.{name}"
        _table(where, given, {"sha256", "budget_usd", "requests_per_minute", "tokens_per_minute"})
        digest = str(given["sha256"]).lower()
        if len(digest) != 64 or set(digest) - set("0123456789abcdef"):
            raise ConfigError(f"{where}.sha256 must be what `python -m sluice key` prints")
        if digest in teams:
            raise ConfigError(f"{where} has the same key as {teams[digest].name}")
        rpm = _amount(f"{where}.requests_per_minute", given["requests_per_minute"], int)
        tpm = _amount(f"{where}.tokens_per_minute", given["tokens_per_minute"], int)
        if not rpm or not tpm:
            raise ConfigError(f"{where}: a limit of 0 per minute would block the team; remove the team instead")
        teams[digest] = Team(name, _amount(f"{where}.budget_usd", given["budget_usd"]), rpm, tpm)
    return Config(providers, models, teams, warnings)
