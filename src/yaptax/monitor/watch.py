"""`yaptax.watch(client)`: measure the language tax on every call a client makes, with one line.

    from openai import OpenAI
    import yaptax

    client = yaptax.watch(OpenAI(), app="support-bot")

Works with OpenAI (chat.completions, responses, embeddings) and Anthropic (messages) clients, sync and async,
streaming or not, and with any OpenAI-compatible provider used through the OpenAI SDK. The client is patched in
place and returned. Your calls behave exactly as before: the numbers are taken from the request and the
provider's usage report and stored on a background thread, and any failure in that bookkeeping is swallowed.
"""

from __future__ import annotations

import inspect
import time
from typing import Any

from .ledger import Ledger

_default: Ledger | None = None


def default_ledger() -> Ledger:
    global _default
    if _default is None:
        _default = Ledger()
    return _default


def _get(obj: Any, key: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def watch(client, app: str = "", language: str | None = None, ledger: Ledger | None = None,
          provider: str | None = None):
    """Patch `client` so every call is measured. app: your label (a product or feature); language: the users'
    language when you know it (hi, es, tam_Taml, ...), which beats guessing for Latin-script languages."""
    led = ledger or default_ledger()
    opts = {"app": app, "hint": language, "ledger": led}
    patched = False
    chat = _get(_get(client, "chat"), "completions")
    if chat is not None and hasattr(chat, "create"):
        _patch(chat, "create", "chat", provider or _provider(client, "openai"), opts)
        patched = True
    responses = _get(client, "responses")
    if responses is not None and hasattr(responses, "create"):
        _patch(responses, "create", "responses", provider or _provider(client, "openai"), opts)
        patched = True
    embeddings = _get(client, "embeddings")
    if embeddings is not None and hasattr(embeddings, "create"):
        _patch(embeddings, "create", "embeddings", provider or _provider(client, "openai"), opts)
        patched = True
    messages = _get(client, "messages")
    if messages is not None and hasattr(messages, "create") and chat is None:
        _patch(messages, "create", "anthropic", provider or "anthropic", opts)
        patched = True
    if not patched:
        raise TypeError("yaptax.watch needs an OpenAI or Anthropic SDK client (or one with the same shape)")
    return client


def _provider(client, default: str) -> str:
    url = str(_get(client, "base_url", "") or "")
    for host, name in (("openai.com", "openai"), ("anthropic.com", "anthropic"), ("googleapis.com", "gemini"),
                       ("deepseek", "deepseek"), ("groq", "groq"), ("openrouter", "openrouter"),
                       ("mistral", "mistral"), ("together", "together"), ("localhost", "local"),
                       ("127.0.0.1", "local")):
        if host in url:
            return name
    return default if not url else "openai-compatible"


def _patch(obj, attr: str, kind: str, provider: str, opts: dict) -> None:
    orig = getattr(obj, attr)
    if getattr(orig, "_yaptax_watched", False):
        return

    def wrapper(*args, **kwargs):
        started = time.time()
        try:
            pairs, model, hint = _request(kind, kwargs, opts)
        except Exception:
            pairs, model, hint = [], str(kwargs.get("model", "?")), opts["hint"]
        stream = bool(kwargs.get("stream"))
        try:
            res = orig(*args, **kwargs)
        except Exception as e:
            _record(opts, kind, provider, model, pairs, hint, None, "", stream, started, _status(e))
            raise
        if inspect.isawaitable(res):
            async def finish():
                try:
                    out = await res
                except Exception as e:
                    _record(opts, kind, provider, model, pairs, hint, None, "", stream, started, _status(e))
                    raise
                return _after(out, kind, provider, model, pairs, hint, stream, started, opts)
            return finish()
        return _after(res, kind, provider, model, pairs, hint, stream, started, opts)

    wrapper._yaptax_watched = True  # type: ignore[attr-defined]
    wrapper.__wrapped__ = orig  # type: ignore[attr-defined]
    setattr(obj, attr, wrapper)


def _status(e: Exception) -> int:
    s = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    return int(s) if isinstance(s, int) and s >= 400 else 599


def _request(kind: str, kw: dict, opts: dict):
    from . import measure

    model = str(kw.get("model") or "?")
    hint = opts["hint"]
    if kind == "chat":
        pairs = measure.parts(messages=kw.get("messages"))
    elif kind == "responses":
        pairs = measure.parts(system=kw.get("instructions"), prompt=kw.get("input"))
    elif kind == "embeddings":
        pairs = measure.parts(prompt=kw.get("input"))
    else:  # anthropic
        pairs = measure.parts(messages=kw.get("messages"), system=kw.get("system"))
    return pairs, model, hint


def _usage(kind: str, u) -> dict | None:
    if u is None:
        return None
    if kind == "anthropic":
        inp = _get(u, "input_tokens")
        out = _get(u, "output_tokens")
        if inp is None and out is None:
            return None
        cache_read = _get(u, "cache_read_input_tokens") or 0
        cache_write = _get(u, "cache_creation_input_tokens") or 0
        res = {"cached": cache_read}
        if inp is not None:
            res["prompt"] = (inp or 0) + cache_read + cache_write
        if out is not None:
            res["completion"] = out
        return res
    if kind == "responses":
        res = {}
        if _get(u, "input_tokens") is not None:
            res["prompt"] = _get(u, "input_tokens")
        if _get(u, "output_tokens") is not None:
            res["completion"] = _get(u, "output_tokens")
        res["reasoning"] = _get(_get(u, "output_tokens_details"), "reasoning_tokens") or 0
        res["cached"] = _get(_get(u, "input_tokens_details"), "cached_tokens") or 0
        return res or None
    res = {}
    if _get(u, "prompt_tokens") is not None:
        res["prompt"] = _get(u, "prompt_tokens")
    if kind == "embeddings":
        res["completion"] = 0
    elif _get(u, "completion_tokens") is not None:
        res["completion"] = _get(u, "completion_tokens")
    res["reasoning"] = _get(_get(u, "completion_tokens_details"), "reasoning_tokens") or 0
    res["cached"] = _get(_get(u, "prompt_tokens_details"), "cached_tokens") or 0
    return res or None


def answer_text(kind: str, resp) -> str:
    """The visible answer, from a finished (non-streaming) response."""
    try:
        if kind == "chat":
            return "\n".join(_get(_get(c, "message"), "content") or "" for c in _get(resp, "choices") or [])
        if kind == "responses":
            t = _get(resp, "output_text")
            if isinstance(t, str):
                return t
            out = []
            for item in _get(resp, "output") or []:
                for c in _get(item, "content") or []:
                    if isinstance(_get(c, "text"), str):
                        out.append(_get(c, "text"))
            return "\n".join(out)
        if kind == "anthropic":
            return "\n".join(_get(b, "text") or "" for b in _get(resp, "content") or []
                             if _get(b, "type") == "text")
    except Exception:
        pass
    return ""


def _after(res, kind, provider, model, pairs, hint, stream, started, opts):
    if stream:
        return _wrap_stream(res, kind, provider, model, pairs, hint, started, opts)
    try:
        real_model = str(_get(res, "model") or model)
        _record(opts, kind, provider, real_model, pairs, hint, _usage(kind, _get(res, "usage")),
                answer_text(kind, res), False, started, 200)
    except Exception:
        pass
    return res


def _record(opts, kind, provider, model, pairs, hint, usage, answer, stream, started, status):
    try:
        opts["ledger"].submit(source="sdk", provider=provider, model=model, pairs=pairs, usage_numbers=usage,
                              answer=answer, hint=hint, app=opts["app"], streamed=stream,
                              latency_ms=int((time.time() - started) * 1000), status=status)
    except Exception:
        pass


# ---------------------------------------------------------------- streams

class StreamState:
    """Collects the answer text and usage from stream events of any of the supported shapes."""

    def __init__(self, kind: str):
        self.kind = kind
        self.text: list[str] = []
        self.usage: dict | None = None
        self.model: str | None = None

    def absorb(self, ev) -> None:
        try:
            self._absorb(ev)
        except Exception:
            pass

    def _absorb(self, ev) -> None:
        typ = _get(ev, "type")
        if self.kind == "anthropic":
            if typ == "message_start":
                msg = _get(ev, "message")
                self.model = _get(msg, "model") or self.model
                self.usage = _usage("anthropic", _get(msg, "usage")) or self.usage
            elif typ == "content_block_delta":
                d = _get(ev, "delta")
                if _get(d, "type") == "text_delta":
                    self.text.append(_get(d, "text") or "")
            elif typ == "message_delta":
                out = _get(_get(ev, "usage"), "output_tokens")
                if out is not None:
                    self.usage = {**(self.usage or {}), "completion": out}
            return
        if self.kind == "responses" or (isinstance(typ, str) and typ.startswith("response.")):
            if typ == "response.output_text.delta":
                self.text.append(_get(ev, "delta") or "")
            elif typ in ("response.completed", "response.incomplete"):
                r = _get(ev, "response")
                self.model = _get(r, "model") or self.model
                self.usage = _usage("responses", _get(r, "usage")) or self.usage
            return
        self.model = _get(ev, "model") or self.model
        for ch in _get(ev, "choices") or []:
            c = _get(_get(ch, "delta"), "content")
            if isinstance(c, str):
                self.text.append(c)
        u = _get(ev, "usage")
        if u:
            self.usage = _usage("chat", u)


def _wrap_stream(inner, kind, provider, model, pairs, hint, started, opts):
    state = StreamState(kind)

    def done(status=200):
        _record(opts, kind, provider, state.model or model, pairs, hint, state.usage, "".join(state.text), True,
                started, status)

    if hasattr(inner, "__aiter__"):
        return _AsyncStream(inner, state, done)
    return _SyncStream(inner, state, done)


class _SyncStream:
    def __init__(self, inner, state, done):
        self._inner, self._state, self._done = inner, state, done
        self._it = None
        self._finished = False

    def _finish(self, status=200):
        if not self._finished:
            self._finished = True
            self._done(status)

    def __iter__(self):
        return self

    def __next__(self):
        if self._it is None:
            self._it = iter(self._inner)
        try:
            ev = next(self._it)
        except StopIteration:
            self._finish()
            raise
        except Exception:
            self._finish(599)
            raise
        self._state.absorb(ev)
        return ev

    def __enter__(self):
        if hasattr(self._inner, "__enter__"):
            self._inner.__enter__()
        return self

    def __exit__(self, *exc):
        try:
            if hasattr(self._inner, "__exit__"):
                return self._inner.__exit__(*exc)
        finally:
            self._finish()

    def close(self):
        try:
            if hasattr(self._inner, "close"):
                self._inner.close()
        finally:
            self._finish()

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _AsyncStream:
    def __init__(self, inner, state, done):
        self._inner, self._state, self._done = inner, state, done
        self._it = None
        self._finished = False

    def _finish(self, status=200):
        if not self._finished:
            self._finished = True
            self._done(status)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._it is None:
            self._it = self._inner.__aiter__()
        try:
            ev = await self._it.__anext__()
        except StopAsyncIteration:
            self._finish()
            raise
        except Exception:
            self._finish(599)
            raise
        self._state.absorb(ev)
        return ev

    async def __aenter__(self):
        if hasattr(self._inner, "__aenter__"):
            await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc):
        try:
            if hasattr(self._inner, "__aexit__"):
                return await self._inner.__aexit__(*exc)
        finally:
            self._finish()

    async def close(self):
        try:
            if hasattr(self._inner, "close"):
                r = self._inner.close()
                if inspect.isawaitable(r):
                    await r
        finally:
            self._finish()

    def __getattr__(self, name):
        return getattr(self._inner, name)
