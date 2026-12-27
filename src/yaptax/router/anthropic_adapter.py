"""Claude behind the router: OpenAI-style chat requests in, Claude's Messages API out, OpenAI-style answers back.

Your app keeps speaking the OpenAI chat format to the router; for a model with provider = "anthropic" the
router calls Claude with the official Anthropic SDK and converts the answer back, streaming included.

Converted: system/developer messages, text and image parts, tools and tool calls, tool results, max_tokens,
stop, reasoning_effort (sent as Claude's effort), streaming and usage. Dropped, because current Claude
models reject them: temperature, top_p, and other sampling settings. Forced tool choice ("required" or a named
function) is passed through, but some Claude models answer it with an error; "auto" always works.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, AsyncIterator

from .toolcalls import Collector

DEFAULT_MAX_TOKENS = 16000
FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "tool_use": "tool_calls",
          "refusal": "content_filter", "pause_turn": "stop"}
EFFORT = {"none": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh",
          "max": "max"}


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _image_block(part: dict) -> dict | None:
    url = (part.get("image_url") or {}).get("url") if isinstance(part.get("image_url"), dict) else part.get("image_url")
    if not isinstance(url, str):
        return None
    if url.startswith("data:"):
        head, _, data = url.partition(",")
        media = head[5:].split(";")[0] or "image/png"
        return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}
    return {"type": "image", "source": {"type": "url", "url": url}}


def _blocks(content: Any) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    out = []
    for p in content or []:
        if not isinstance(p, dict):
            continue
        if p.get("type") == "text" and p.get("text"):
            out.append({"type": "text", "text": p["text"]})
        elif p.get("type") == "image_url":
            img = _image_block(p)
            if img:
                out.append(img)
    return out


def to_anthropic(body: dict, upstream: str, prompt_cache: bool = False) -> dict:
    """OpenAI chat-completions body -> keyword arguments for anthropic `messages.create`."""
    system_parts: list[str] = []
    messages: list[dict] = []
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role in ("system", "developer"):
            t = _text_of(m.get("content"))
            if t:
                system_parts.append(t)
        elif role == "user":
            blocks = _blocks(m.get("content"))
            if blocks:
                messages.append({"role": "user", "content": blocks})
        elif role == "assistant":
            blocks = _blocks(m.get("content"))
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                blocks.append({"type": "tool_use", "id": call.get("id") or f"toolu_{uuid.uuid4().hex[:20]}",
                               "name": fn.get("name", ""), "input": args if isinstance(args, dict) else {}})
            if blocks:
                messages.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": m.get("tool_call_id"),
                                                           "content": _text_of(m.get("content")) or "(empty)"}]})
    params: dict[str, Any] = {
        "model": upstream,
        "messages": messages,
        "max_tokens": int(body.get("max_completion_tokens") or body.get("max_tokens") or DEFAULT_MAX_TOKENS),
    }
    if system_parts:
        params["system"] = "\n\n".join(system_parts)
    stop = body.get("stop")
    if stop:
        params["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    tools = [t.get("function") for t in body.get("tools") or [] if isinstance(t, dict) and t.get("type") == "function"]
    if tools:
        params["tools"] = [{"name": f["name"], "description": f.get("description", ""),
                            "input_schema": f.get("parameters") or {"type": "object", "properties": {}}}
                           for f in tools if f and f.get("name")]
        choice = body.get("tool_choice")
        if choice == "none":
            params["tool_choice"] = {"type": "none"}
        elif choice == "required":
            params["tool_choice"] = {"type": "any"}
        elif isinstance(choice, dict) and (choice.get("function") or {}).get("name"):
            params["tool_choice"] = {"type": "tool", "name": choice["function"]["name"]}
        if body.get("parallel_tool_calls") is False and choice != "none":
            params["tool_choice"] = {**params.get("tool_choice", {"type": "auto"}), "disable_parallel_tool_use": True}
    effort = EFFORT.get(str(body.get("reasoning_effort") or "").lower())
    if effort:
        params["output_config"] = {"effort": effort}
    if prompt_cache:
        params["cache_control"] = {"type": "ephemeral"}
    return params


def _usage(u: Any) -> dict:
    u = u if isinstance(u, dict) else (u.model_dump() if hasattr(u, "model_dump") else {})
    cached = int(u.get("cache_read_input_tokens") or 0)
    written = int(u.get("cache_creation_input_tokens") or 0)
    prompt = int(u.get("input_tokens") or 0) + cached + written
    out = int(u.get("output_tokens") or 0)
    return {"prompt_tokens": prompt, "completion_tokens": out, "total_tokens": prompt + out,
            "prompt_tokens_details": {"cached_tokens": cached}}


def from_anthropic(msg: Any, model_name: str) -> dict:
    """An anthropic Message (object or dict) -> an OpenAI chat.completion dict."""
    d = msg if isinstance(msg, dict) else msg.model_dump()
    texts, calls = [], []
    for b in d.get("content") or []:
        if b.get("type") == "text":
            texts.append(b.get("text", ""))
        elif b.get("type") == "tool_use":
            calls.append({"id": b.get("id"), "type": "function",
                          "function": {"name": b.get("name"), "arguments": json.dumps(b.get("input") or {},
                                                                                       ensure_ascii=False)}})
    message: dict[str, Any] = {"role": "assistant", "content": "".join(texts) if texts or not calls else None}
    if calls:
        message["tool_calls"] = calls
    return {
        "id": d.get("id") or f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{"index": 0, "message": message, "finish_reason": FINISH.get(d.get("stop_reason"), "stop")}],
        "usage": _usage(d.get("usage") or {}),
    }


def error_body(e: Exception) -> tuple[int, dict]:
    status = int(getattr(e, "status_code", 502) or 502)
    message = getattr(e, "message", None) or str(e)
    return status, {"error": {"message": str(message)[:500], "type": "upstream_error", "provider": "anthropic"}}


async def complete(client: Any, params: dict, model_name: str) -> tuple[int, dict]:
    try:
        msg = await client.messages.create(**params)
    except Exception as e:  # noqa: BLE001 - anthropic.APIStatusError / APIConnectionError become HTTP errors
        return error_body(e)
    return 200, from_anthropic(msg, model_name)


def _chunk(cid: str, model_name: str, delta: dict, finish: str | None = None, usage: dict | None = None) -> bytes:
    obj: dict[str, Any] = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                           "model": model_name, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage is not None:
        obj["choices"] = []
        obj["usage"] = usage
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")


async def stream(client: Any, params: dict, model_name: str, sink: dict) -> AsyncIterator[bytes]:
    """Stream Claude's answer as OpenAI chunks. Fills sink["usage"], sink["text"] and sink["calls"] for the router's log.
    Nothing is sent before Claude accepts the request: if it does not, sink["failed"] is the status and the first piece
    is the error."""
    cid = f"chatcmpl-{uuid.uuid4().hex}"
    parts: list[str] = []
    tool_index: dict[int, int] = {}
    calls = Collector()
    opened = False
    try:
        async with client.messages.stream(**params) as s:
            opened = True
            yield _chunk(cid, model_name, {"role": "assistant", "content": ""})
            async for ev in s:
                kind = getattr(ev, "type", None)
                if kind == "content_block_start" and getattr(ev.content_block, "type", None) == "tool_use":
                    i = tool_index.setdefault(ev.index, len(tool_index))
                    delta = {"tool_calls": [{"index": i, "id": ev.content_block.id, "type": "function",
                                             "function": {"name": ev.content_block.name, "arguments": ""}}]}
                    calls.add(delta["tool_calls"])
                    yield _chunk(cid, model_name, delta)
                elif kind == "content_block_delta":
                    dt = getattr(ev.delta, "type", None)
                    if dt == "text_delta":
                        parts.append(ev.delta.text)
                        yield _chunk(cid, model_name, {"content": ev.delta.text})
                    elif dt == "input_json_delta" and ev.index in tool_index:
                        delta = {"tool_calls": [{"index": tool_index[ev.index],
                                                 "function": {"arguments": ev.delta.partial_json}}]}
                        calls.add(delta["tool_calls"])
                        yield _chunk(cid, model_name, delta)
            final = await s.get_final_message()
        usage = _usage(final.usage)
        sink["usage"], sink["text"], sink["calls"] = usage, "".join(parts), calls.calls
        yield _chunk(cid, model_name, {}, FINISH.get(final.stop_reason, "stop"))
        yield _chunk(cid, model_name, {}, usage=usage)
    except Exception as e:  # noqa: BLE001 - report mid-stream failures in-band, as OpenAI-style errors
        sink["text"] = "".join(parts)
        status, body = error_body(e)
        if not opened:
            sink["failed"] = status
        yield f"data: {json.dumps(body, ensure_ascii=False)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"
