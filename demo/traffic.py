"""Four teams asking all the time, while the providers fail one after the other."""

import asyncio
import random

import httpx2 as httpx

GATEWAY, PROVIDERS = "http://gateway:8000/v1", "http://providers:9000"
RATES = {"support": 4, "search": 3, "research": 2, "interns": 1.5}  # requests per second
OUTAGES = [  # seconds of quiet, then what breaks and for how long
    (60, {"openai": "down"}, 60),
    (60, {"openai": "busy"}, 45),
    (45, {"openai": "hang", "anthropic": "overloaded"}, 45),
]
QUESTIONS = ["Summarise this ticket.", "Which orders are late?", "Rewrite this politely.", "What changed since May?"]


async def ask(http: httpx.AsyncClient):
    body = {
        "model": random.choice(["smart", "smart", "fast"]),
        "messages": [{"role": "user", "content": random.choice(QUESTIONS) + " context" * random.randint(20, 400)}],
        "max_tokens": random.randint(20, 400),
        "stream": random.random() < 0.5,
    }
    try:
        await http.post("/chat/completions", json=body)  # how it went is on the dashboard
    except httpx.TransportError as error:
        print(f"the gateway did not answer: {error!r}", flush=True)


async def team(name: str, rate: float):
    async with asyncio.TaskGroup() as running:
        headers = {"authorization": f"Bearer demo-{name}"}
        async with httpx.AsyncClient(base_url=GATEWAY, headers=headers, timeout=60) as http:
            while True:
                await asyncio.sleep(random.expovariate(rate))
                running.create_task(ask(http))


async def outages():
    async with httpx.AsyncClient(base_url=PROVIDERS) as http:
        while True:
            for quiet, faults, seconds in OUTAGES:
                await asyncio.sleep(quiet)
                for provider, fault in faults.items():
                    print(f"{provider}: {fault} for {seconds} s", flush=True)
                    await http.post(f"/{provider}/fault/{fault}")
                await asyncio.sleep(seconds)
                for provider in faults:
                    await http.post(f"/{provider}/fault/ok")


async def main():
    async with asyncio.TaskGroup() as group:
        group.create_task(outages())
        for name, rate in RATES.items():
            group.create_task(team(name, rate))


asyncio.run(main())
