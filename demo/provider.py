"""Stand-in for OpenAI, Anthropic and Ollama: speaks both protocols, costs nothing, and breaks on command.

    curl -X POST localhost:9000/openai/fault/down

Faults: ok, down (500), busy (429), overloaded (529), key (401), bad (400), hang (never answers),
odd (answers something that is no answer), nobill (leaves out the token counts), cut (stops in the middle of a stream).
"""

import asyncio
import json
import os
import random
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

FAULTS = {"down": 500, "busy": 429, "overloaded": 529, "key": 401, "bad": 400}
WORDS = "This answer comes from a stand-in provider, so that you can watch the gateway work without any keys. ".split()

app = FastAPI()
fault: dict[str, str] = {}
seen: dict[str, list] = {}  # what each provider was asked, for the tests
pace = {"seconds": float(os.environ.get("PACE", 0))}  # how long an answer takes


@app.post("/{name}/fault/{kind}")
async def set_fault(name: str, kind: str):
    fault[name] = kind
    return {name: kind}


async def _start(name: str, request: Request) -> tuple[dict, JSONResponse | None]:
    body = await request.json()
    seen.setdefault(name, []).append(body)
    del seen[name][:-100]
    kind = fault.get(name, "ok")
    if kind == "hang":
        await asyncio.sleep(3600)
    if kind == "odd":
        return body, JSONResponse({"choices": "?", "usage": 5, "content": 1, "type": "message"})
    if status := FAULTS.get(kind):
        error = {"type": "error", "error": {"type": "api_error", "message": f"{name} says {kind}"}}
        return body, JSONResponse(error, status, {"retry-after": "7"} if kind == "busy" else None)
    return body, None


def _words(body: dict) -> list[str]:
    count = min(body.get("max_tokens") or body.get("max_completion_tokens") or 40, len(WORDS))
    return [w + " " for w in WORDS[:count]]


async def _pause(words: int):
    if pace["seconds"]:
        await asyncio.sleep(random.lognormvariate(0, 0.35) * pace["seconds"] / words)


@app.post("/{name}/v1/chat/completions")
async def openai(name: str, request: Request):
    body, failure = await _start(name, request)
    if failure:
        return failure
    words, prompt = _words(body), len(json.dumps(body["messages"])) // 4
    usage = {"prompt_tokens": prompt, "completion_tokens": len(words), "total_tokens": prompt + len(words)}
    base = {"id": "chatcmpl-demo", "created": int(time.time()), "model": body["model"]}
    if not body.get("stream"):
        for _ in words:
            await _pause(len(words))
        message = {"role": "assistant", "content": "".join(words)}
        choices = [{"index": 0, "message": message, "finish_reason": "stop"}]
        if fault.get(name) == "nobill":
            usage = None
        return base | {"object": "chat.completion", "choices": choices, "usage": usage}

    async def events():
        def event(delta, finish=None, **more):
            choices = [{"index": 0, "delta": delta, "finish_reason": finish}]
            chunk = base | {"object": "chat.completion.chunk", "choices": choices} | more
            return f"data: {json.dumps(chunk)}\n\n"

        yield event({"role": "assistant", "content": ""})
        for number, word in enumerate(words):
            await _pause(len(words))
            if fault.get(name) == "cut" and number == 3:
                return
            yield event({"content": word})
        yield event({}, "stop")
        if fault.get(name) != "nobill":
            yield event({}, choices=[], usage=usage)
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/{name}/v1/messages")
async def anthropic(name: str, request: Request):
    body, failure = await _start(name, request)
    if failure:
        return failure
    words, prompt = _words(body), len(json.dumps(body["messages"])) // 4
    tool = (body.get("tools") or [None])[0]

    async def events():
        def event(kind, **data):
            return f"event: {kind}\ndata: {json.dumps({'type': kind} | data)}\n\n"

        message = {"id": "msg_demo", "type": "message", "role": "assistant", "model": body["model"], "content": []}
        usage = {"input_tokens": prompt, "output_tokens": 1}
        yield event("message_start", message=message | {"stop_reason": None, "stop_sequence": None, "usage": usage})
        yield event("content_block_start", index=0, content_block={"type": "text", "text": ""})
        for number, word in enumerate(words):
            await _pause(len(words))
            if fault.get(name) == "cut" and number == 3:
                yield event("error", error={"type": "overloaded_error", "message": "Overloaded"})
                return
            yield event("content_block_delta", index=0, delta={"type": "text_delta", "text": word})
        yield event("content_block_stop", index=0)
        if tool:
            block = {"type": "tool_use", "id": "toolu_demo", "name": tool["name"], "input": {}}
            yield event("content_block_start", index=1, content_block=block)
            for part in ('{"city": ', '"Pune"}'):
                yield event("content_block_delta", index=1, delta={"type": "input_json_delta", "partial_json": part})
            yield event("content_block_stop", index=1)
        reason = {"stop_reason": "tool_use" if tool else "end_turn", "stop_sequence": None}
        yield event("message_delta", delta=reason, usage={"output_tokens": len(words)})
        yield event("message_stop")

    return StreamingResponse(events(), media_type="text/event-stream")
