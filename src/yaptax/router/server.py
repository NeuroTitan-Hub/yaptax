"""The router as an OpenAI-compatible HTTP server.

Point an OpenAI client at http://localhost:8787/v1 and send model="yaptax-auto". The router picks the model for
each request, forwards it to that model's provider with the team's own key, and records the saving.

Endpoints:
    POST /v1/chat/completions   routed (model "yaptax-auto" or "auto") or pinned (a configured model name)
    GET  /v1/models             the configured models plus "yaptax-auto"
    GET  /stats                 totals for the dashboard (JSON)
    GET  /                      the savings dashboard
    GET  /health

Headers on every routed answer: x-yaptax-model, x-yaptax-lang, and (non-streaming) x-yaptax-saved-usd.
Send x-yaptax-lang: hi (or hin_Deva) to state the language instead of letting yaptax guess it.
With autopilot on, send x-yaptax-conversation: <any id> so a whole chat stays on one model (see autopilot.py).
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from importlib import resources

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from .. import __version__, slim as slimmer
from . import anthropic_adapter, engine, toolcalls
from .autopilot import Assignment, Autopilot, http_caller, shown
from .config import Config, Model
from .quality import Reply
from .store import Store

AUTO = {"yaptax-auto", "auto"}


def _headers(m: Model) -> dict:
    h = {"Content-Type": "application/json"}
    key = os.environ.get(m.api_key_env) if m.api_key_env else None
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def _next(status: int, ap: Assignment | None) -> bool:
    """Try the baseline after this error? Always when autopilot picked the model: the user did not ask for it. When your
    own rules picked it, a rejected request or a wrong key is something you need to see."""
    return ap is not None or status not in (400, 401, 403, 404, 422)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "yaptax_router_error"}}, status_code=status)


def create_app(cfg: Config, store: Store | None = None, transport: httpx.AsyncBaseTransport | None = None,
               anthropic_clients: dict | None = None) -> FastAPI:
    store = store or Store(cfg.database)
    client = httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(120.0, connect=10.0))
    claude_clients: dict = dict(anthropic_clients or {})  # model name -> AsyncAnthropic (tests pass fakes)

    def claude(m: Model):
        if m.name not in claude_clients:
            import anthropic  # optional: pip install 'yaptax[claude]'

            key = os.environ.get(m.api_key_env) if m.api_key_env else None
            claude_clients[m.name] = anthropic.AsyncAnthropic(api_key=key, base_url=m.base_url or None,
                                                              max_retries=1)
        return claude_clients[m.name]

    pilot = Autopilot(cfg, store, http_caller(client, claude))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await pilot.drain()
        await client.aclose()

    app = FastAPI(title="yaptax router", version=__version__, lifespan=lifespan)
    app.state.autopilot = pilot
    dashboard = resources.files("yaptax.router").joinpath("dashboard.html").read_text(encoding="utf-8")

    def log(d: engine.Decision, pinned: bool, status: int, usage: dict | None, started: float, fell_back: bool,
            answer_text: str = "", ap: Assignment | None = None, body: dict | None = None,
            answer: Reply | None = None) -> engine.Outcome | None:
        if status >= 400:
            store.record(lang=d.lang, lang_source=d.lang_source, model=d.chosen.name, baseline=cfg.baseline,
                         pinned=int(pinned), prompt_tokens=0, completion_tokens=0, usage_reported=0, cost=0.0,
                         baseline_cost=0.0, saved=0.0, latency_ms=int((time.time() - started) * 1000), status=status,
                         fell_back=int(fell_back))
            return None
        reported = bool(usage and "prompt_tokens" in usage and "completion_tokens" in usage)
        if reported:
            p, c = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
        else:  # provider gave no usage: count it ourselves
            chosen_c = next((x for x in d.candidates if x.model == d.chosen.name), None)
            p = chosen_c.input_tokens if chosen_c else 0
            c = engine.count_tokens(answer_text, d.chosen.tokenizer, d.lang, d.chosen)[0] if answer_text else 0
        o = engine.settle(cfg, d, p, c)
        store.record(lang=d.lang, lang_source=d.lang_source, model=d.chosen.name, baseline=cfg.baseline,
                     pinned=int(pinned), prompt_tokens=p, completion_tokens=c, usage_reported=int(reported),
                     cost=o.cost, baseline_cost=o.baseline_cost, saved=o.saved,
                     latency_ms=int((time.time() - started) * 1000), status=200, fell_back=int(fell_back))
        if ap is not None:
            pilot.record(ap, d, o.cost)
            pilot.after(ap, body or {}, d.chosen.name, answer, o.cost)
        return o

    @app.get("/health")
    async def health() -> dict:
        return {"ok": True, "version": __version__, "models": list(cfg.models), "baseline": cfg.baseline}

    @app.get("/v1/models")
    async def models() -> dict:
        ids = ["yaptax-auto", *cfg.models]
        return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "yaptax"} for i in ids]}

    @app.get("/stats")
    async def stats() -> dict:
        s = store.summary()
        s["baseline"] = cfg.baseline
        s["demo"] = cfg.demo
        if pilot.on:
            s["autopilot"] = {"policy": pilot.policy.id if pilot.policy else None, "problem": pilot.error,
                              "notes": list(pilot.policy.notes) if pilot.policy else []}
        return s

    @app.get("/", response_class=HTMLResponse)
    async def home() -> str:
        return dashboard

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        started = time.time()
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return _error(400, "request body is not valid JSON")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _error(400, "messages must be a non-empty list")
        requested = body.get("model") or "yaptax-auto"
        if requested not in AUTO and requested not in cfg.models:
            return _error(400, f"unknown model {requested!r}; use 'yaptax-auto' or one of: {', '.join(cfg.models)}")

        slim_saved = 0
        if cfg.slim:
            slimmed = slimmer.slim_messages(messages)
            slim_saved = max(0, engine.count_tokens(engine.message_text(messages), "o200k", "eng_Latn")[0]
                             - engine.count_tokens(engine.message_text(slimmed), "o200k", "eng_Latn")[0])
            messages = slimmed
            body = {**body, "messages": slimmed}
        d = engine.decide(cfg, messages, request.headers.get("x-yaptax-lang"), *toolcalls.overhead(body))
        pinned = requested not in AUTO
        ap: Assignment | None = None
        if pinned:
            d = replace(d, chosen=cfg.models[requested])
        elif pilot.on:
            d, ap = pilot.assign(body, d, request.headers.get("x-yaptax-conversation"))
        baseline_d = replace(d, chosen=cfg.models[cfg.baseline])
        no_fallback = d.chosen.name == cfg.baseline or pinned or cfg.denied(d.lang, cfg.baseline)
        tries = [d] if no_fallback else [d, baseline_d]

        extra = {"x-yaptax-slim-saved-tokens": str(slim_saved)} if cfg.slim else {}
        if body.get("stream"):
            resp = await _stream(body, tries, pinned, started, ap)
            resp.headers.update(extra)
            return resp

        last: httpx.Response | None = None
        for i, attempt in enumerate(tries):
            if attempt.chosen.provider == "anthropic":
                try:
                    params = anthropic_adapter.to_anthropic(body, attempt.chosen.upstream, attempt.chosen.prompt_cache)
                    status, data = await anthropic_adapter.complete(claude(attempt.chosen), params,
                                                                    attempt.chosen.name)
                except ImportError:
                    return _error(500, "Claude models need: pip install 'yaptax[claude]'")
                if status >= 400:
                    log(attempt, pinned, status, None, started, i > 0)
                    if i + 1 < len(tries) and _next(status, ap):
                        continue
                    return JSONResponse(data, status_code=status, headers={"x-yaptax-model": attempt.chosen.name,
                                                                           "x-yaptax-lang": attempt.lang, **extra})
                o = log(attempt, pinned, 200, data.get("usage"), started, i > 0, _answer_text(data),
                        ap, body, _reply(data))
                return JSONResponse(data, status_code=200, headers={
                    "x-yaptax-model": attempt.chosen.name, "x-yaptax-lang": attempt.lang,
                    "x-yaptax-saved-usd": f"{o.saved:.8f}" if o else "0", **extra})
            payload = {**body, "model": attempt.chosen.upstream}
            try:
                r = await client.post(f"{attempt.chosen.base_url}/chat/completions", json=payload,
                                      headers=_headers(attempt.chosen))
            except httpx.HTTPError as e:
                log(attempt, pinned, 502, None, started, i > 0)
                if i + 1 < len(tries):
                    continue
                return _error(502, f"could not reach {attempt.chosen.name}: {type(e).__name__}")
            last = r
            if r.status_code >= 400:
                log(attempt, pinned, r.status_code, None, started, i > 0)
                if i + 1 < len(tries) and _next(r.status_code, ap):
                    continue
                return JSONResponse(_safe_json(r), status_code=r.status_code,
                                    headers={"x-yaptax-model": attempt.chosen.name, "x-yaptax-lang": attempt.lang})
            data = _safe_json(r)
            text = _answer_text(data)
            o = log(attempt, pinned, 200, data.get("usage") if isinstance(data, dict) else None, started, i > 0, text,
                    ap, body, _reply(data))
            headers = {"x-yaptax-model": attempt.chosen.name, "x-yaptax-lang": attempt.lang,
                       "x-yaptax-saved-usd": f"{o.saved:.8f}" if o else "0", **extra}
            return JSONResponse(data, status_code=200, headers=headers)
        return _error(502, "no model answered") if last is None else JSONResponse(_safe_json(last), last.status_code)

    async def _stream(body: dict, tries: list[engine.Decision], pinned: bool, started: float,
                      ap: Assignment | None = None):
        for i, attempt in enumerate(tries):
            if attempt.chosen.provider == "anthropic":
                try:
                    params = anthropic_adapter.to_anthropic(body, attempt.chosen.upstream, attempt.chosen.prompt_cache)
                    c = claude(attempt.chosen)
                except ImportError:
                    return _error(500, "Claude models need: pip install 'yaptax[claude]'")

                sink: dict = {}
                pieces = anthropic_adapter.stream(c, params, attempt.chosen.name, sink)
                head = await anext(pieces)
                if "failed" in sink and i + 1 < len(tries) and _next(sink["failed"], ap):
                    await pieces.aclose()
                    log(attempt, pinned, sink["failed"], None, started, i > 0)
                    continue

                async def cgen(head=head, pieces=pieces, sink=sink, attempt=attempt, fell_back=i > 0):
                    try:
                        yield head
                        async for piece in pieces:
                            yield piece
                    finally:
                        log(attempt, pinned, 200 if "usage" in sink else 502, sink.get("usage"), started,
                            fell_back, sink.get("text", ""), ap, body,
                            Reply(sink["text"], calls=sink["calls"]) if "usage" in sink else None)

                return StreamingResponse(cgen(), media_type="text/event-stream",
                                         headers={"x-yaptax-model": attempt.chosen.name, "x-yaptax-lang": attempt.lang})
            payload = {**body, "model": attempt.chosen.upstream,
                       "stream_options": {**(body.get("stream_options") or {}), "include_usage": True}}
            req = client.build_request("POST", f"{attempt.chosen.base_url}/chat/completions", json=payload,
                                       headers=_headers(attempt.chosen))
            try:
                r = await client.send(req, stream=True)
            except httpx.HTTPError as e:
                log(attempt, pinned, 502, None, started, i > 0)
                if i + 1 < len(tries):
                    continue
                return _error(502, f"could not reach {attempt.chosen.name}: {type(e).__name__}")
            if r.status_code >= 400:
                content = await r.aread()
                await r.aclose()
                log(attempt, pinned, r.status_code, None, started, i > 0)
                if i + 1 < len(tries) and _next(r.status_code, ap):
                    continue
                return JSONResponse(_safe_json_bytes(content), status_code=r.status_code)

            async def gen(r=r, attempt=attempt, fell_back=i > 0):
                usage, parts, text, calls, whole = None, [], [], toolcalls.Collector(), False
                try:
                    async for line in r.aiter_lines():
                        if line.startswith("data:"):
                            chunk = line[5:].strip()
                            whole = whole or chunk == "[DONE]"
                            if chunk and chunk != "[DONE]":
                                try:
                                    obj = json.loads(chunk)
                                    usage = obj.get("usage") or usage
                                    for ch in obj.get("choices") or []:
                                        delta = ch.get("delta") or {}
                                        calls.add(delta.get("tool_calls"))
                                        for k in ("content", "reasoning", "reasoning_content"):
                                            if isinstance(delta.get(k), str):
                                                parts.append(delta[k])
                                                if k == "content":
                                                    text.append(delta[k])
                                except json.JSONDecodeError:
                                    pass
                        yield (line + "\n").encode("utf-8")
                finally:
                    await r.aclose()
                    log(attempt, pinned, 200, usage, started, fell_back, _with_calls(parts, calls.calls), ap, body,
                        Reply("".join(text), calls=calls.calls) if whole else None)

            return StreamingResponse(gen(), media_type="text/event-stream",
                                     headers={"x-yaptax-model": attempt.chosen.name, "x-yaptax-lang": attempt.lang})
        return _error(502, "no model answered")

    return app


def _safe_json(r: httpx.Response):
    try:
        return r.json()
    except ValueError:
        return {"error": {"message": r.text[:500], "type": "upstream_error"}}


def _safe_json_bytes(b: bytes):
    try:
        return json.loads(b)
    except ValueError:
        return {"error": {"message": b[:500].decode("utf-8", "replace"), "type": "upstream_error"}}


def _reply(data) -> Reply | None:
    """The answer as the app gets it, to compare. None when there is nothing we can read."""
    try:
        text, calls = shown(data)
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    return Reply(text, calls=calls)


def _with_calls(parts: list[str], calls: tuple[toolcalls.Call, ...]) -> str:
    """Everything billed as output, for when we have to count it ourselves."""
    return "\n".join(["".join(parts), *(f"{c.name} {c.arguments}" for c in calls)])


def _answer_text(data) -> str:
    if not isinstance(data, dict):
        return ""
    out = []
    for ch in data.get("choices") or []:
        msg = ch.get("message") or {}
        # Thinking models bill their reasoning as output tokens too, so count it when we count ourselves.
        for k in ("reasoning", "reasoning_content", "content"):
            if isinstance(msg.get(k), str) and msg[k]:
                out.append(msg[k])
        out.extend(f"{c.name} {c.arguments}" for c in toolcalls.read(msg))
    return "\n".join(out)
