"""Budgets and rate limits, kept in Redis so that every copy of the gateway shares them.

One script checks the budget and both token buckets and takes from them in a single atomic step.
A request that is turned away takes nothing.
"""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from redis.asyncio import Redis

from .config import Team

NANO = 1_000_000_000  # money is counted in whole billionths of a dollar
HOLD_SECONDS = 3600  # a hold left behind by a crash is released after this long

BUCKET = """
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
local function level(key, per_minute)
  local b = redis.call('HMGET', key, 'level', 'at')
  if not b[1] then return per_minute end
  return math.min(per_minute, b[1] + math.max(0, now - b[2]) * per_minute / 60000)
end
local function save(key, value)
  redis.call('HSET', key, 'level', tostring(value), 'at', now)
  redis.call('PEXPIRE', key, 3600000)
end
local function held(key)
  redis.call('ZREMRANGEBYSCORE', key, '-inf', now)
  local sum = 0
  for _, hold in ipairs(redis.call('ZRANGE', key, 0, -1)) do sum = sum + tonumber(hold:match(':(%d+)$')) end
  return sum
end
"""

ADMIT = (
    BUCKET
    + """
local spent, holds, requests, tokens = KEYS[1], KEYS[2], KEYS[3], KEYS[4]
local budget, most = tonumber(ARGV[1]), tonumber(ARGV[2])
local rpm, tpm, prompt = tonumber(ARGV[3]), tonumber(ARGV[4]), tonumber(ARGV[5])
local left = budget - tonumber(redis.call('GET', spent) or 0) - held(holds)
if most > 0 and most > left then return {'budget', string.format('%.0f', left)} end
local r = level(requests, rpm)
if r < 1 then return {'requests', math.ceil((1 - r) * 60000 / rpm)} end
-- A prompt larger than the whole bucket passes when the bucket is full, and leaves it in debt.
local need = math.min(prompt, tpm)
local k = level(tokens, tpm)
if k < need then return {'tokens', math.ceil((need - k) * 60000 / tpm)} end
save(requests, r - 1)
save(tokens, k - prompt)
redis.call('ZADD', holds, now + ARGV[7], ARGV[6])
redis.call('PEXPIRE', holds, ARGV[7])
return {'ok', 0}
"""
)

SETTLE = (
    BUCKET
    + """
redis.call('ZREM', KEYS[2], ARGV[1])
redis.call('INCRBY', KEYS[1], ARGV[2])
redis.call('EXPIRE', KEYS[1], 5356800)
save(KEYS[3], level(KEYS[3], tonumber(ARGV[3])) - tonumber(ARGV[4]))
return 1
"""
)

STATE = BUCKET + "return {redis.call('GET', KEYS[1]) or '0', string.format('%.0f', held(KEYS[2]))}"


@dataclass(frozen=True)
class Refused(Exception):
    reason: str  # budget, requests or tokens
    amount: float  # dollars left, or seconds to wait


@dataclass(frozen=True)
class Hold:
    team: Team
    spent_key: str
    member: str
    prompt_tokens: int


def _keys(team: Team) -> tuple[str, str, str, str]:
    base = f"sluice:{{{team.name}}}"  # the braces keep a team on one node of a Redis cluster
    return f"{base}:spent:{datetime.now(UTC):%Y-%m}", f"{base}:holds", f"{base}:requests", f"{base}:tokens"


class Limits:
    def __init__(self, redis: Redis):
        self.redis = redis
        self._admit = redis.register_script(ADMIT)
        self._settle = redis.register_script(SETTLE)
        self._state = redis.register_script(STATE)

    async def admit(self, team: Team, most_usd: float, prompt_tokens: int) -> Hold:
        """Sets aside the most this request can cost, or raises Refused."""
        most = round(most_usd * NANO)
        keys = _keys(team)
        member = f"{uuid.uuid4().hex}:{most}"
        limits = (team.requests_per_minute, team.tokens_per_minute, prompt_tokens)
        verdict, amount = await self._admit(
            keys=keys, args=[round(team.budget_usd * NANO), most, *limits, member, HOLD_SECONDS * 1000]
        )
        reason = verdict.decode()
        if reason != "ok":
            raise Refused(reason, float(amount) / (NANO if reason == "budget" else 1000))
        return Hold(team, keys[0], member, prompt_tokens)

    async def settle(self, hold: Hold, cost_usd: float, tokens: int) -> None:
        """Replaces the hold by what the request really used. The month is the one it was admitted in."""
        _, holds, _, bucket = _keys(hold.team)
        await self._settle(
            keys=[hold.spent_key, holds, bucket],
            args=[hold.member, round(cost_usd * NANO), hold.team.tokens_per_minute, tokens - hold.prompt_tokens],
        )

    async def state(self, team: Team) -> tuple[float, float]:
        """Dollars spent this month, and dollars set aside for requests that are still running."""
        spent, held = await self._state(keys=_keys(team)[:2])
        return int(spent) / NANO, int(held) / NANO
