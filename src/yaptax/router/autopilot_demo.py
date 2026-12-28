"""`yaptax autopilot demo`: watch it switch one language, refuse another, and prove the saving.

The router, the random control group, the checks, the stop and the proof are the real ones. The models are fake: every
model echoes the question back, except that `cheap-b` is broken for Tamil and answers in English. The judge is fake
too and calls every pair a tie, so what stops `cheap-b` is the language check. Prices are made up. No keys, no cost.

With `--tools` every chat has two steps: look up an order with a tool, then answer. Here `cheap-b` answers in the right
language but leaves out the order number when it calls the tool. The app of the demo is fake too: no tool is ever run.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import tempfile
from pathlib import Path

import httpx

from .. import proof
from . import autopilot, config, engine, toolcalls
from .demo import prompts
from .mock import create_mock
from .server import create_app
from .store import Store

HINDI, TAMIL = "hin_Deva", "tam_Taml"
FIND = [{"type": "function", "function": {"name": "find_order", "description": "Look up an order by its number",
                                          "parameters": {"type": "object", "required": ["number"],
                                                         "properties": {"number": {"type": "integer"}}}}}]


class _FakeModels(httpx.AsyncBaseTransport):
    def __init__(self, cfg):
        self.echo = httpx.ASGITransport(app=create_mock(cfg))

    async def handle_async_request(self, request):
        body = json.loads(await request.aread())
        if body.get("tools"):
            return await self._with_tools(request, body)
        fixed = {"judge": "TIE", "cheap-b": "Thank you for your message. We will look into it."}.get(body["model"])
        if fixed is None:
            return await self.echo.handle_async_request(request)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": fixed}}],
                                         "usage": {"prompt_tokens": 200, "completion_tokens": 12}})


    async def _with_tools(self, request, body):
        if body["messages"][-1]["role"] == "tool":
            return await self.echo.handle_async_request(request)
        number = int(re.search(r"#(\d+)", engine.user_text(body["messages"]))[1])
        args = json.dumps({} if body["model"] == "cheap-b" else {"number": number})
        size = engine.count_tokens("\n".join([engine.message_text(body["messages"]), *toolcalls.overhead(body)]), "o200k", "eng_Latn")[0]
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "find_order", "arguments": args}}]}}],
            "usage": {"prompt_tokens": size, "completion_tokens": 15}})


def run(conversations: int = 600, seed: int = 2, out=print, tools: bool = False) -> dict:
    """Send the traffic and return the counts, as `yaptax autopilot export` would. The same seed gives the same result.
    When the bad model is stopped is a matter of chance. With tools, seed 2 is a typical run: half of all seeds stop
    it by chat 106, 9 out of 10 by chat 265, and 1 in 550 not within 600 chats."""
    return asyncio.run(_run(conversations, seed, out, tools))


async def _run(conversations: int, seed: int, out, tools: bool) -> dict:
    kind = proof.WITH_TOOLS if tools else ""
    stop = autopilot.STOP_TOOLS if tools else autopilot.STOP
    texts = {lg: [p["text"] for p in prompts() if p["lang"] == short] for lg, short in ((HINDI, "hi"), (TAMIL, "ta"))}
    r = random.Random(seed)
    with tempfile.TemporaryDirectory() as tmp:
        pol = Path(tmp) / "policy.json"
        pol.write_text(json.dumps({"schema": 1, "id": "demo", "languages": {
            HINDI + kind: {"model": "cheap-a", "exposure": 0.5, "check": 0.1, "stop": stop},
            TAMIL + kind: {"model": "cheap-b", "exposure": 0.0, "check": 0.1, "stop": stop}}}), encoding="utf-8")
        price = {"base_url": "http://fake/v1"}
        cfg = config.from_dict({
            "baseline": "big", "autopilot": {"policy": str(pol), "judge": "judge"}, "models": [
                {"name": "big", "tokenizer": "o200k", "input_per_million": 2, "output_per_million": 8, **price},
                {"name": "cheap-a", "tokenizer": "o200k", "input_per_million": 0.5, "output_per_million": 2, **price},
                {"name": "cheap-b", "tokenizer": "o200k", "input_per_million": 0.4, "output_per_million": 1.6, **price},
                {"name": "judge", "tokenizer": "o200k", "input_per_million": 0.1, "output_per_million": 0.4, **price}]})
        store = Store(":memory:")
        app = create_app(cfg, store=store, transport=_FakeModels(cfg))
        pilot = app.state.autopilot
        pilot._chance = random.Random(seed).random      # which chats are checked
        pilot._salt = f"demo {seed}"                    # which group a chat is in
        out(f"Sending {conversations} made-up support chats {'with a tool ' if tools else ''}in Hindi and Tamil through the real router. The models and "
            "prices are fake.\n")
        seen_stop = False
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router") as c:
            for i in range(conversations):
                lang = HINDI if i % 3 else TAMIL
                text = " ".join(r.choice(texts[lang]) for _ in range(r.randint(1, 5)))
                chat = {"model": "yaptax-auto", "messages": [{"role": "user", "content": text}]}
                if tools:
                    chat = {**chat, "tools": FIND, "messages": [{"role": "user", "content": f"{text} #{1000 + i}"}]}
                for _ in range(2 if tools else 1):
                    resp = await c.post("/v1/chat/completions", json=chat,
                                        headers={"x-yaptax-lang": lang, "x-yaptax-conversation": str(i)})
                    resp.raise_for_status()
                    await pilot.drain()
                    said = resp.json()["choices"][0]["message"]
                    chat["messages"] = [*chat["messages"], said, {"role": "tool", "tool_call_id": "call_1",
                                                                  "content": "on its way, arrives tomorrow"}]
                if not seen_stop and store.ap_halts():
                    seen_stop = True
                    row = next(q for q in store.ap_export()["checks"] if q["lang"] == TAMIL + kind)
                    why = "leaves out the order number" if tools else "answers in English"
                    out(f"chat {i + 1:>4}: cheap-b is out for Tamil: {row['judged']} background checks, {row['good']} good. It "
                        f"{why}. No user ever saw it.")
                elif i + 1 in (100, 300, conversations):
                    p = proof.prove(store.ap_export(), lang=HINDI + kind)
                    what = (f"proven saving so far {proof._usd(p.proven)}" if p.claimable
                            else f"too early to claim a saving (needs {proof.MIN_UNITS} chats in each group)")
                    out(f"chat {i + 1:>4}: Hindi is split by chance between cheap-a and the baseline, {what}.")
        return autopilot.export(cfg, store)
