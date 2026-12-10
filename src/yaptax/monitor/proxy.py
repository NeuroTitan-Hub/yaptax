"""The monitor as a local pass-through proxy, for apps in any language.

    yaptax monitor                       # proxy and dashboard on http://127.0.0.1:8788
    OPENAI_BASE_URL=http://127.0.0.1:8788/v1                      (OpenAI SDKs and most OpenAI-compatible tools)
    ANTHROPIC_BASE_URL=http://127.0.0.1:8788/anthropic             (Anthropic SDKs)

Requests go to the real provider unchanged, with your own key from your own request headers; yaptax never stores
a key. Answers come back unchanged, streamed or not. On the way, the call is reduced to counts and stored in the
local ledger. Optional request headers (removed before forwarding):
    x-yaptax-app: support-bot      a label for the product or feature
    x-yaptax-lang: es              the users' language, when you know it

With an access token (yaptax monitor --token, or automatic when listening beyond this machine), proxy requests
need it too: send x-yaptax-token, or put it in the base URL: http://HOST:8788/t/TOKEN/v1
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .. import __version__
from . import web
from .ledger import Ledger
from .watch import StreamState, _usage, answer_text

OPENAI_UPSTREAM = "https://api.openai.com/v1"
ANTHROPIC_UPSTREAM = "https://api.anthropic.com"
MEASURED = {"chat/completions": "chat", "responses": "responses", "embeddings": "embeddings",
            "v1/messages": "anthropic"}
_DROP_REQ = {"host", "content-length", "accept-encoding", "connection"}
_DROP_RESP = {"content-length", "content-encoding", "transfer-encoding", "connection"}


def create_app(ledger: Ledger, openai_upstream: str = OPENAI_UPSTREAM, anthropic_upstream: str = ANTHROPIC_UPSTREAM,
               transport: httpx.AsyncBaseTransport | None = None, provider_name: str | None = None,
               token: str | None = None) -> FastAPI:
    client = httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(600.0, connect=15.0))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await client.aclose()
        ledger.flush()

    app = FastAPI(title="yaptax monitor", version=__version__, lifespan=lifespan)
    info = {"openai": openai_upstream.rstrip("/"), "anthropic": anthropic_upstream.rstrip("/")}
    oa_provider = provider_name or ("openai" if "api.openai.com" in openai_upstream else "openai-compatible")

    for path in ("/", "/api/summary", "/report.md", "/health"):
        async def page(request: Request, _p=path):
            status, ctype, body, more = web.respond(_p, dict(request.query_params), dict(request.headers), ledger,
                                                    token, info)
            return Response(body, status_code=status, media_type=ctype, headers=more)
        app.add_api_route(path, page, methods=["GET"])

    async def forward(request: Request, upstream: str, sub: str, provider: str):
        started = time.time()
        raw = await request.body()
        headers = {k: v for k, v in request.headers.items()
                   if k.lower() not in _DROP_REQ and not k.lower().startswith("x-yaptax-")
                   and not (k.lower() == "cookie" and web.COOKIE in v)}
        app_label = request.headers.get("x-yaptax-app", "")
        hint = request.headers.get("x-yaptax-lang")
        kind = MEASURED.get(sub) if request.method == "POST" else None
        body = None
        if kind:
            try:
                body = json.loads(raw)
            except ValueError:
                kind = None
        url = f"{upstream}/{sub}"
        if request.url.query:
            url += f"?{request.url.query}"

        def record(model, usage, answer, stream, status):
            if not kind:
                return
            try:
                pairs, _, _ = _request_pairs(kind, body)
                ledger.submit(source="proxy", provider=provider, model=model, pairs=pairs, usage_numbers=usage,
                              answer=answer, hint=hint, app=app_label, streamed=stream,
                              latency_ms=int((time.time() - started) * 1000), status=status)
            except Exception:
                pass

        model = str((body or {}).get("model") or "?")
        if kind and body and body.get("stream"):
            req = client.build_request(request.method, url, content=raw, headers=headers)
            try:
                r = await client.send(req, stream=True)
            except httpx.HTTPError as e:
                record(model, None, "", True, 502)
                return JSONResponse({"error": {"message": f"yaptax monitor could not reach {upstream}: "
                                                          f"{type(e).__name__}", "type": "yaptax_proxy_error"}},
                                    status_code=502)
            if r.status_code >= 400:
                content = await r.aread()
                await r.aclose()
                record(model, None, "", True, r.status_code)
                return Response(content, status_code=r.status_code, headers=_resp_headers(r))
            state = StreamState(kind)

            async def gen():
                try:
                    async for line in r.aiter_lines():
                        if line.startswith("data:"):
                            chunk = line[5:].strip()
                            if chunk and chunk != "[DONE]":
                                try:
                                    state.absorb(json.loads(chunk))
                                except ValueError:
                                    pass
                        yield (line + "\n").encode("utf-8")
                finally:
                    await r.aclose()
                    record(state.model or model, state.usage, "".join(state.text), True, 200)

            return StreamingResponse(gen(), status_code=r.status_code, headers=_resp_headers(r))

        try:
            r = await client.request(request.method, url, content=raw, headers=headers)
        except httpx.HTTPError as e:
            record(model, None, "", False, 502)
            return JSONResponse({"error": {"message": f"yaptax monitor could not reach {upstream}: "
                                                      f"{type(e).__name__}", "type": "yaptax_proxy_error"}},
                                status_code=502)
        if kind:
            if r.status_code >= 400:
                record(model, None, "", False, r.status_code)
            else:
                try:
                    data = r.json()
                    record(str(data.get("model") or model), _usage(kind, data.get("usage")),
                           answer_text(kind, data), False, 200)
                except ValueError:
                    record(model, None, "", False, 200)
        return Response(r.content, status_code=r.status_code, headers=_resp_headers(r))

    def denied(request: Request, path_token: str | None) -> JSONResponse | None:
        presented = path_token or request.headers.get("x-yaptax-token", "")
        if web.token_ok(token, presented):
            return None
        return JSONResponse({"error": {"message": "yaptax monitor needs its access token: send x-yaptax-token or "
                                                  "use the base URL http://HOST:PORT/t/TOKEN/v1",
                                       "type": "yaptax_auth_error"}}, status_code=401)

    methods = ["GET", "POST", "PUT", "PATCH", "DELETE"]

    @app.api_route("/v1/{sub:path}", methods=methods)
    async def openai_route(sub: str, request: Request):
        return denied(request, None) or await forward(request, info["openai"], sub, oa_provider)

    @app.api_route("/anthropic/{sub:path}", methods=methods)
    async def anthropic_route(sub: str, request: Request):
        return denied(request, None) or await forward(request, info["anthropic"], sub, "anthropic")

    @app.api_route("/t/{tok}/v1/{sub:path}", methods=methods)
    async def openai_route_t(tok: str, sub: str, request: Request):
        return denied(request, tok) or await forward(request, info["openai"], sub, oa_provider)

    @app.api_route("/t/{tok}/anthropic/{sub:path}", methods=methods)
    async def anthropic_route_t(tok: str, sub: str, request: Request):
        return denied(request, tok) or await forward(request, info["anthropic"], sub, "anthropic")

    return app


def _resp_headers(r: httpx.Response) -> dict:
    return {k: v for k, v in r.headers.items() if k.lower() not in _DROP_RESP}


def _request_pairs(kind: str, body: dict):
    from . import measure

    if kind == "chat":
        return measure.parts(messages=body.get("messages")), None, None
    if kind == "responses":
        return measure.parts(system=body.get("instructions"), prompt=body.get("input")), None, None
    if kind == "embeddings":
        return measure.parts(prompt=body.get("input")), None, None
    return measure.parts(messages=body.get("messages"), system=body.get("system")), None, None
