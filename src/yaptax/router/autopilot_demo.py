"""`yaptax autopilot demo`: watch it switch one language, refuse another, and prove the saving.

The router, the random control group, the checks, the stop and the proof are the real ones. The models are fake: every
model echoes the question back, except that `cheap-b` is broken for Tamil and answers in English. The judge is fake
too and calls every pair a tie, so what stops `cheap-b` is the language check. Prices are made up. No keys, no cost.
"""

from __future__ import annotations

import asyncio
import json
import random
import tempfile
from pathlib import Path

import httpx

from .. import proof
from . import autopilot, config
from .demo import prompts
from .mock import create_mock
from .server import create_app
from .store import Store

HINDI, TAMIL = "hin_Deva", "tam_Taml"
STOP = [[5, 1], [10, 5], [20, 13], [40, 30]]


class _FakeModels(httpx.AsyncBaseTransport):
    def __init__(self, cfg):
        self.echo = httpx.ASGITransport(app=create_mock(cfg))

    async def handle_async_request(self, request):
        body = json.loads(await request.aread())
        fixed = {"judge": "TIE", "cheap-b": "Thank you for your message. We will look into it."}.get(body["model"])
        if fixed is None:
            return await self.echo.handle_async_request(request)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": fixed}}],
                                         "usage": {"prompt_tokens": 200, "completion_tokens": 12}})


def run(conversations: int = 600, seed: int = 1, out=print) -> dict:
    """Send the traffic and return the counts, as `yaptax autopilot export` would."""
    return asyncio.run(_run(conversations, seed, out))


async def _run(conversations: int, seed: int, out) -> dict:
    texts = {lg: [p["text"] for p in prompts() if p["lang"] == short] for lg, short in ((HINDI, "hi"), (TAMIL, "ta"))}
    r = random.Random(seed)
    with tempfile.TemporaryDirectory() as tmp:
        pol = Path(tmp) / "policy.json"
        pol.write_text(json.dumps({"schema": 1, "id": "demo", "languages": {
            HINDI: {"model": "cheap-a", "exposure": 0.5, "check": 0.1, "stop": STOP},
            TAMIL: {"model": "cheap-b", "exposure": 0.0, "check": 0.1, "stop": STOP}}}), encoding="utf-8")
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
        out(f"Sending {conversations} made-up support chats in Hindi and Tamil through the real router. The models and "
            "prices are fake.\n")
        seen_stop = False
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router") as c:
            for i in range(conversations):
                lang = HINDI if i % 3 else TAMIL
                text = " ".join(r.choice(texts[lang]) for _ in range(r.randint(1, 5)))
                resp = await c.post("/v1/chat/completions", headers={"x-yaptax-lang": lang, "x-yaptax-conversation": str(i)},
                                    json={"model": "yaptax-auto", "messages": [{"role": "user", "content": text}]})
                resp.raise_for_status()
                await pilot.drain()
                if not seen_stop and store.ap_halts():
                    seen_stop = True
                    row = next(q for q in store.ap_export()["checks"] if q["lang"] == TAMIL)
                    out(f"chat {i + 1:>4}: cheap-b is out for Tamil: {row['judged']} background checks, {row['good']} good. It "
                        "answers in English. No user ever saw it.")
                elif i + 1 in (100, 300, conversations):
                    p = proof.prove(store.ap_export(), lang=HINDI)
                    what = (f"proven saving so far {proof._usd(p.proven)}" if p.claimable
                            else f"too early to claim a saving (needs {proof.MIN_UNITS} chats in each group)")
                    out(f"chat {i + 1:>4}: Hindi is split by chance between cheap-a and the baseline, {what}.")
        return autopilot.export(cfg, store)
