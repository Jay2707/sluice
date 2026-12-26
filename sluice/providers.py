"""The two protocols the gateway speaks: OpenAI's chat completions (OpenAI, Ollama) and Anthropic's messages.

Both take and give OpenAI's format, so nothing outside this file knows which provider answered.
"""

import json
import time
from collections.abc import AsyncIterator

import anthropic
import httpx2 as httpx

from .config import Provider, Usage

CALLERS_FAULT = {400, 413, 422}  # another provider would refuse the same request


class ProviderError(Exception):
    """The provider did not answer. `usage` is what it may bill anyway."""

    def __init__(self, reason: str, message: str, status: int = 502, retry_after=None, usage=None):
        super().__init__(message)
        self.reason, self.message, self.status = reason, message, status
        self.usage = usage or Usage()
        try:
            self.retry_after = float(retry_after)
        except (TypeError, ValueError):  # absent, or a date
            self.retry_after = None

    @property
    def callers_fault(self) -> bool:
        return self.status in CALLERS_FAULT


class Unsupported(Exception):
    """This provider has no equivalent for something in the request."""


class BadRequest(Exception):
    pass


def _error(status: int, message: str, retry_after=None, kind: str | None = None) -> ProviderError:
    return ProviderError(kind or f"http_{status}", message, status, retry_after)


# ---------------------------------------------------------------- OpenAI and Ollama


def _openai_usage(raw: dict | None) -> Usage | None:
    if not raw:
        return None
    details = raw.get("prompt_tokens_details") or {}
    return Usage(
        raw.get("prompt_tokens") or 0,
        details.get("cached_tokens") or 0,
        details.get("cache_write_tokens") or 0,
        raw.get("completion_tokens") or 0,
    )


class OpenAI:
    def __init__(self, provider: Provider):
        self.http = httpx.AsyncClient(
            base_url=provider.base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {provider.key}"} if provider.key else {},
            timeout=httpx.Timeout(provider.timeout, connect=5),
            limits=httpx.Limits(max_connections=1000, max_keepalive_connections=200),
        )

    async def close(self):
        await self.http.aclose()

    def translate(self, body: dict, model: str, max_tokens: int) -> dict:
        body = {k: v for k, v in body.items() if k not in ("max_tokens", "stream_options")}
        body |= {"model": model, "max_completion_tokens": max_tokens}
        if body.get("stream"):
            body["stream_options"] = {"include_usage": True}
        return body

    async def _send(self, body: dict) -> httpx.Response:
        try:
            request = self.http.build_request("POST", "chat/completions", json=body)
            response = await self.http.send(request, stream=True)
            if response.is_success:
                return response
            text = (await response.aread()).decode(errors="replace")
            await response.aclose()
        except httpx.TimeoutException as error:
            raise ProviderError("timeout", "no answer in time", 504) from error
        except httpx.TransportError as error:
            raise ProviderError("unreachable", type(error).__name__) from error
        try:
            message = json.loads(text)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = text[:300]
        raise _error(response.status_code, message, response.headers.get("retry-after"))

    async def complete(self, body: dict) -> tuple[dict, Usage]:
        response = await self._send(body)
        try:
            answer = json.loads(await response.aread())
            if not answer.get("choices"):
                raise ProviderError("broken_answer", "an answer without choices")
            return answer, _openai_usage(answer.get("usage")) or Usage()
        except httpx.TimeoutException as error:
            raise ProviderError("timeout", "no answer in time", 504) from error
        except (httpx.TransportError, ValueError, AttributeError) as error:
            raise ProviderError("broken_answer", type(error).__name__) from error
        finally:
            await response.aclose()

    async def stream(self, body: dict) -> AsyncIterator[tuple[dict | None, Usage | None]]:
        """Gives (chunk, usage) pairs. Either can be None."""
        response = await self._send(body)
        try:
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                chunk = json.loads(data)
                if error := chunk.get("error"):
                    raise ProviderError("broken_stream", str(error.get("message", error))[:300])
                usage = _openai_usage(chunk.pop("usage", None))
                yield (chunk if chunk.get("choices") else None), usage
            raise ProviderError("broken_stream", "the stream stopped before its end")
        except httpx.TimeoutException as error:
            raise ProviderError("timeout", "the stream went quiet", 504) from error
        except (httpx.TransportError, ValueError, AttributeError) as error:
            raise ProviderError("broken_stream", type(error).__name__) from error
        finally:
            await response.aclose()


# ---------------------------------------------------------------- Anthropic

FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    # A refusal is an answer. Asking the next provider instead would be shopping for a yes.
    "refusal": "content_filter",
}
EFFORT = {"none": "low", "minimal": "low"} | {e: e for e in ("low", "medium", "high", "xhigh", "max")}


def _text(content) -> str:
    if content is None or isinstance(content, str):
        return content or ""
    return "\n".join(part.get("text", "") for part in content if part.get("type") == "text")


def _blocks(content) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks = []
    for part in content or []:
        if part["type"] == "text":
            blocks.append({"type": "text", "text": part["text"]})
        elif part["type"] == "image_url":
            url = part["image_url"]["url"]
            source = {"type": "url", "url": url}
            if url.startswith("data:"):
                head, _, data = url.partition(",")
                source = {"type": "base64", "media_type": head[5:].removesuffix(";base64"), "data": data}
            blocks.append({"type": "image", "source": source})
    return blocks


def _messages(messages: list[dict]) -> tuple[str, list[dict]]:
    system, out = [], []
    for message in messages:
        role, content = message["role"], message.get("content")
        if role in ("system", "developer"):
            system.append(_text(content))
            continue
        if role == "tool":
            role = "user"
            blocks = [{"type": "tool_result", "tool_use_id": message["tool_call_id"], "content": _blocks(content)}]
        else:
            blocks = _blocks(content)
            for call in message.get("tool_calls") or []:
                function = call["function"]
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": function["name"],
                        "input": json.loads(function["arguments"] or "{}"),
                    }
                )
        if out and out[-1]["role"] == role:  # the results of parallel tool calls belong in one message
            out[-1]["content"] += blocks
        elif blocks:
            out.append({"role": role, "content": blocks})
    return "\n\n".join(filter(None, system)), out


def to_anthropic(body: dict, model: str, max_tokens: int) -> dict:
    """OpenAI request -> Anthropic request. Sampling settings are left out: Claude no longer takes them."""
    if (body.get("n") or 1) > 1:
        raise Unsupported("n")
    for name in ("logprobs", "top_logprobs", "logit_bias"):
        if body.get(name):
            raise Unsupported(name)
    try:
        system, messages = _messages(body["messages"])
        out = {"model": model, "max_tokens": max_tokens, "messages": messages}
        if system:
            out["system"] = system
        if stop := body.get("stop"):
            out["stop_sequences"] = [stop] if isinstance(stop, str) else stop
        if tools := body.get("tools"):
            out["tools"] = [
                {
                    "name": f["name"],
                    "input_schema": f.get("parameters") or {"type": "object", "properties": {}},
                    **{k: f[k] for k in ("description", "strict") if f.get(k)},
                }
                for f in (tool["function"] for tool in tools)
            ]
            choice = body.get("tool_choice") or "auto"
            if choice not in ("auto", "none"):
                raise Unsupported("a forced tool_choice")
            out["tool_choice"] = {"type": choice}
            if choice == "auto" and body.get("parallel_tool_calls") is False:
                out["tool_choice"]["disable_parallel_tool_use"] = True
        config = {}
        if effort := body.get("reasoning_effort"):
            config["effort"] = EFFORT[effort]
        shape = body.get("response_format") or {"type": "text"}
        if shape["type"] == "json_schema":
            config["format"] = {"type": "json_schema", "schema": shape["json_schema"]["schema"]}
        elif shape["type"] != "text":
            raise Unsupported(f"response_format {shape['type']}")
        if config:
            out["output_config"] = config
        return out
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise BadRequest(f"the request is not a valid chat completion: {error!r}") from error


def _anthropic_usage(raw) -> Usage:
    cached, written = raw.cache_read_input_tokens or 0, raw.cache_creation_input_tokens or 0
    return Usage((raw.input_tokens or 0) + cached + written, cached, written, raw.output_tokens or 0)


def _anthropic_error(error: Exception) -> ProviderError:
    if isinstance(error, anthropic.APITimeoutError | httpx.TimeoutException):
        return ProviderError("timeout", "no answer in time", 504)
    if isinstance(error, anthropic.APIStatusError):
        # An error in the middle of a stream has status 200 and says what happened in its type.
        status = error.status_code if error.status_code >= 400 else 502
        reason = None if error.status_code >= 400 else (error.type or "broken_stream")
        return _error(status, error.api_message or str(error), error.response.headers.get("retry-after"), reason)
    return ProviderError("unreachable", type(error).__name__)


class Anthropic:
    def __init__(self, provider: Provider):
        self.client = anthropic.AsyncAnthropic(
            api_key=provider.key,
            base_url=provider.base_url,
            timeout=httpx.Timeout(provider.timeout, connect=5),
            max_retries=0,  # the gateway moves on to the next provider instead
            open_telemetry=False,  # its traces repeat the gateway's, and can be made to hold prompts
        )

    async def close(self):
        await self.client.close()

    def translate(self, body: dict, model: str, max_tokens: int) -> dict:
        return to_anthropic(body, model, max_tokens)

    async def complete(self, body: dict) -> tuple[dict, Usage]:
        try:
            # Streamed even here, so that the timeout measures silence and not the length of the answer.
            async with self.client.messages.stream(**body) as stream:
                message = await stream.get_final_message()
        except (anthropic.APIError, httpx.TransportError) as error:
            raise _anthropic_error(error) from error
        except ValueError as error:
            raise ProviderError("broken_answer", str(error)) from error
        usage = _anthropic_usage(message.usage)
        if message.stop_reason not in FINISH:
            raise ProviderError(message.stop_reason or "broken_answer", "no usable answer", usage=usage)
        text = "".join(block.text for block in message.content if block.type == "text")
        calls = [
            {"id": b.id, "type": "function", "function": {"name": b.name, "arguments": json.dumps(b.input)}}
            for b in message.content
            if b.type == "tool_use"
        ]
        answer = {"role": "assistant", "content": text or None} | ({"tool_calls": calls} if calls else {})
        return {
            "id": message.id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": message.model,
            "choices": [{"index": 0, "message": answer, "finish_reason": FINISH[message.stop_reason]}],
            "usage": usage_dict(usage),
        }, usage

    async def stream(self, body: dict) -> AsyncIterator[tuple[dict | None, Usage | None]]:
        head, calls, usage, stop = {}, -1, Usage(), None

        def chunk(delta: dict, finish=None) -> dict:
            return head | {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        try:
            async with await self.client.messages.create(**body, stream=True) as events:
                async for event in events:
                    match event.type:
                        case "message_start":
                            head = {
                                "id": event.message.id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": event.message.model,
                            }
                            usage = _anthropic_usage(event.message.usage)
                            yield chunk({"role": "assistant", "content": ""}), usage
                        case "content_block_start" if event.content_block.type == "tool_use":
                            calls += 1
                            function = {"name": event.content_block.name, "arguments": ""}
                            call = {"index": calls, "id": event.content_block.id, "type": "function"}
                            yield chunk({"tool_calls": [call | {"function": function}]}), None
                        case "content_block_delta" if event.delta.type == "text_delta":
                            yield chunk({"content": event.delta.text}), None
                        case "content_block_delta" if event.delta.type == "input_json_delta":
                            function = {"arguments": event.delta.partial_json}
                            yield chunk({"tool_calls": [{"index": calls, "function": function}]}), None
                        case "message_delta":
                            stop = event.delta.stop_reason
                            usage = Usage(usage.prompt, usage.cached, usage.written, event.usage.output_tokens)
                        case "message_stop":
                            if stop not in FINISH:
                                raise ProviderError(stop or "broken_stream", "no usable answer", usage=usage)
                            yield chunk({}, FINISH[stop]), usage
                            return
            raise ProviderError("broken_stream", "the stream stopped before its end", usage=usage)
        except (anthropic.APIError, httpx.TransportError) as error:
            raise _anthropic_error(error) from error


def usage_dict(usage: Usage) -> dict:
    return {
        "prompt_tokens": usage.prompt,
        "completion_tokens": usage.completion,
        "total_tokens": usage.prompt + usage.completion,
        "prompt_tokens_details": {"cached_tokens": usage.cached, "cache_write_tokens": usage.written},
    }


KINDS = {"openai": OpenAI, "anthropic": Anthropic}
