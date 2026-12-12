"""yaptax 0.7: the monitor (watch, proxy, ledger, advice, report, dashboard)."""

import asyncio
import json
import time

import httpx
import pytest

import yaptax
from yaptax import cli, tokenizers
from yaptax.monitor import advice, demo, ledger as L, measure, report, web
from yaptax.monitor.ledger import Ledger, score

HINDI = "मेरा ऑर्डर कहाँ है? मुझे अपने पैसे वापस चाहिए। कृपया जल्दी बताइए।"
TAMIL = "என் ஆர்டர் எங்கே? எனக்கு என் பணம் திரும்ப வேண்டும். தயவுசெய்து விரைவில் சொல்லுங்கள்."
SPANISH = "¿Dónde está mi pedido? Quiero que me devuelvan el dinero, por favor."
ENGLISH_SYS = "You are a helpful support assistant. Answer in the customer's language and be brief."


@pytest.fixture
def led(tmp_path):
    return Ledger(tmp_path / "ledger.db")


# ---------------------------------------------------------------- scoring

def test_english_system_prompt_is_not_counted_as_tax():
    only = measure.analyse_request([("user", HINDI)], "gpt-4o")
    mixed = measure.analyse_request([("system", ENGLISH_SYS * 5), ("user", HINDI)], "gpt-4o")
    assert only.lang == "hin_Deva" and only.basis == "index"
    assert 0 < only.english_share < 1
    assert mixed.english_share > only.english_share  # the English part pays no tax
    assert mixed.template and mixed.template_lang == "eng_Latn"


def test_undetected_latin_text_counts_as_english_unless_hinted():
    plain = measure.analyse_request([("user", SPANISH)], "gpt-4o")
    hinted = measure.analyse_request([("user", SPANISH)], "gpt-4o", hint="es")
    assert plain.english_share == 1.0 and plain.lang_source in ("unknown", "guessed")
    assert hinted.lang == "spa_Latn" and hinted.lang_source == "hint" and hinted.english_share < 1


def test_model_tokenizers():
    assert measure.model_tokenizer("gpt-4o-mini") == ("o200k", True)
    assert measure.model_tokenizer("gpt-4-turbo") == ("cl100k", True)
    assert measure.model_tokenizer("openai/gpt-5") == ("o200k", True)
    assert measure.model_tokenizer("deepseek-chat") == ("deepseek-v3", True)
    assert measure.model_tokenizer("claude-sonnet-4-5") == ("o200k", False)


def test_score_uses_reported_usage_and_counts_reasoning_as_english():
    row = score(source="sdk", provider="openai", model="gpt-4o", pairs=[("user", HINDI)],
                usage_numbers={"prompt": 100, "completion": 50, "reasoning": 30, "cached": 0}, answer=HINDI)
    assert row["prompt_tokens"] == 100 and row["completion_tokens"] == 50 and row["usage_reported"] == 1
    assert row["eng_prompt"] < 100
    assert 30 < row["eng_completion"] < 50  # the 30 reasoning tokens count in full


def test_score_counts_text_when_usage_is_missing():
    row = score(source="sdk", provider="x", model="gpt-4o", pairs=[("user", HINDI)], usage_numbers=None,
                answer=HINDI)
    assert row["usage_reported"] == 0 and row["prompt_tokens"] > 0 and row["completion_tokens"] > 0


def test_failed_call_has_no_tokens():
    row = score(source="sdk", provider="x", model="gpt-4o", pairs=[("user", HINDI)], usage_numbers=None,
                status=429)
    assert row["status"] == 429 and row["prompt_tokens"] == 0


# ---------------------------------------------------------------- prices

def test_prices_prefix_match(tmp_path, monkeypatch):
    monkeypatch.setenv("YAPTAX_PRICES", str(tmp_path / "p.json"))
    L.set_price("gpt-4o", 2.5, 10)
    L.set_price("gpt-4o-mini", 0.15, 0.6)
    p = L.load_prices()
    assert L.price_for("gpt-4o-2024-08-06", p) == (2.5, 10)
    assert L.price_for("gpt-4o-mini-2024-07-18", p) == (0.15, 0.6)
    assert L.price_for("claude-x", p) is None
    with pytest.raises(ValueError):
        L.set_price("m", -1, 1)


# ---------------------------------------------------------------- watch (SDK)

class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _chat_resp(text, model="gpt-4o-2024-08-06"):
    return _Obj(model=model, choices=[_Obj(message=_Obj(content=text))],
                usage=_Obj(prompt_tokens=40, completion_tokens=20, prompt_tokens_details=_Obj(cached_tokens=8),
                           completion_tokens_details=_Obj(reasoning_tokens=0)))


class FakeOpenAI:
    base_url = "https://api.openai.com/v1"

    def __init__(self, fail=False):
        self.calls = 0
        test = self

        class Completions:
            def create(self, **kw):
                test.calls += 1
                if fail:
                    raise _Err()
                if kw.get("stream"):
                    return iter([_Obj(model="gpt-4o", choices=[_Obj(delta=_Obj(content=HINDI))], usage=None),
                                 _Obj(model="gpt-4o", choices=[], usage=_Obj(prompt_tokens=33, completion_tokens=11))])
                return _chat_resp(HINDI)

        class Embeddings:
            def create(self, **kw):
                return _Obj(model="text-embedding-3-small", usage=_Obj(prompt_tokens=12, total_tokens=12))

        self.chat = _Obj(completions=Completions())
        self.embeddings = Embeddings()


class _Err(Exception):
    status_code = 429


def test_watch_records_a_chat_call(led):
    client = yaptax.watch(FakeOpenAI(), app="support", ledger=led)
    r = client.chat.completions.create(model="gpt-4o", messages=[{"role": "system", "content": ENGLISH_SYS},
                                                                {"role": "user", "content": HINDI}])
    assert r.choices[0].message.content == HINDI  # the answer is untouched
    led.flush()
    rows = led.rows()
    assert len(rows) == 1
    row = rows[0]
    assert row["lang"] == "hin_Deva" and row["app"] == "support" and row["provider"] == "openai"
    assert row["model"] == "gpt-4o-2024-08-06" and row["prompt_tokens"] == 40 and row["cached_tokens"] == 8
    assert row["eng_prompt"] < 40 and row["template"]


def test_watch_is_idempotent_and_keeps_errors(led):
    fake = FakeOpenAI(fail=True)
    client = yaptax.watch(yaptax.watch(fake, ledger=led), ledger=led)
    with pytest.raises(_Err):
        client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": HINDI}])
    assert fake.calls == 1
    led.flush()
    assert [r["status"] for r in led.rows()] == [429]


def test_watch_streams_and_embeddings(led):
    client = yaptax.watch(FakeOpenAI(), ledger=led)
    chunks = list(client.chat.completions.create(model="gpt-4o", stream=True,
                                                 messages=[{"role": "user", "content": HINDI}]))
    assert len(chunks) == 2
    client.embeddings.create(model="text-embedding-3-small", input=[HINDI, TAMIL])
    led.flush()
    rows = sorted(led.rows(), key=lambda r: r["model"])
    assert [r["prompt_tokens"] for r in rows] == [33, 12]
    assert rows[0]["streamed"] == 1 and rows[0]["completion_tokens"] == 11
    assert rows[1]["completion_tokens"] == 0 and rows[1]["tokenizer"] == "cl100k"


def test_watch_survives_a_broken_ledger(led, monkeypatch):
    def boom(**kw):
        raise RuntimeError("disk full")
    monkeypatch.setattr(led, "submit", boom)
    client = yaptax.watch(FakeOpenAI(), ledger=led)
    assert client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": HINDI}])


class FakeAsyncAnthropic:
    def __init__(self):
        class Messages:
            async def create(self, **kw):
                if kw.get("stream"):
                    async def gen():
                        yield {"type": "message_start", "message": {"model": "claude-x",
                               "usage": {"input_tokens": 50, "cache_read_input_tokens": 10, "output_tokens": 1}}}
                        yield {"type": "content_block_delta", "delta": {"type": "text_delta", "text": TAMIL}}
                        yield {"type": "message_delta", "usage": {"output_tokens": 25}}
                    return _AGen(gen())
                return {"model": "claude-x", "content": [{"type": "text", "text": TAMIL}],
                        "usage": {"input_tokens": 50, "output_tokens": 25, "cache_read_input_tokens": 10}}

        self.messages = Messages()


class _AGen:
    def __init__(self, g):
        self.g = g

    def __aiter__(self):
        return self.g.__aiter__()


def test_watch_async_anthropic(led):
    client = yaptax.watch(FakeAsyncAnthropic(), language="ta", ledger=led)

    async def go():
        await client.messages.create(model="claude-x", system=ENGLISH_SYS, max_tokens=100,
                                     messages=[{"role": "user", "content": [{"type": "text", "text": TAMIL}]}])
        s = await client.messages.create(model="claude-x", stream=True, max_tokens=100,
                                         messages=[{"role": "user", "content": TAMIL}])
        async for _ in s:
            pass

    asyncio.run(go())
    led.flush()
    rows = led.rows()
    assert len(rows) == 2
    for r in rows:
        assert r["provider"] == "anthropic" and r["lang"] == "tam_Taml" and r["lang_source"] == "hint"
        assert r["prompt_tokens"] == 60 and r["completion_tokens"] == 25 and r["cached_tokens"] == 10
        assert r["basis"] == "approx" and r["eng_completion"] < 25


def test_watch_rejects_other_objects():
    with pytest.raises(TypeError):
        yaptax.watch(object())


# ---------------------------------------------------------------- summary, advice, report

def _fill(led, n=20, model="gpt-4", text=TAMIL, system=None, days_ago=0.0):
    now = time.time()
    for i in range(n):
        pairs = ([("system", system)] if system else []) + [("user", text)]
        led.write(score(source="sdk", provider="openai", model=model, pairs=pairs, usage_numbers=None,
                        answer=text, ts=now - days_ago * 86400 - i * 3600 * 3))


def test_summary_and_tokenizer_advice(led):
    _fill(led, 20, "gpt-4", TAMIL)
    _fill(led, 10, "gpt-4o", "Where is my order? I want my money back, please tell me quickly.")
    s = led.summary(days=7, prices={})
    assert s["total"]["calls"] == 30 and 0 < s["total"]["tax_share"] < 1
    tamil = next(r for r in s["languages"] if r["lang"] == "tam_Taml")
    assert tamil["tax_share"] > 0.5 and "cl100k" in tamil["by_tokenizer"]
    eng = next(r for r in s["languages"] if r["lang"] == "eng_Latn")
    assert eng["tax_tokens"] == 0
    tips = [a for a in s["advice"] if a["kind"] == "tokenizer"]
    assert tips and "Tamil" in tips[0]["title"] and tips[0]["tokens"] > 0
    assert s["month_factor"] is not None and s["total"]["cost"] is None


def test_hindi_system_prompt_advice_and_money(led):
    sys_hi = "आप एक सहायक हैं। ग्राहक की भाषा में संक्षेप में उत्तर दें। " * 6
    _fill(led, 12, "gpt-4o", HINDI, system=sys_hi)
    s = led.summary(days=7, prices={"gpt-4o": (2.5, 10.0)})
    assert any(a["kind"] == "template" for a in s["advice"])
    assert s["total"]["cost"] > 0 and 0 < s["total"]["tax_cost"] < s["total"]["cost"]


SYS_HI = "आप एक सहायक हैं। ग्राहक की भाषा में संक्षेप में उत्तर दें। " * 6


def test_system_prompt_tokens_are_on_the_models_tokenizer(led):
    """0.7.0 showed the o200k count for every model, so a cl100k prompt could "save" more tokens than it had."""
    _fill(led, 12, "gpt-4", HINDI, system=SYS_HI)
    s = led.summary(days=7, prices={})
    row = s["templates"][0]
    real = tokenizers.counter("cl100k")(SYS_HI)
    assert row["tokens"] == pytest.approx(real, rel=0.25)          # estimated from the Index ratios
    assert row["tokens"] > 2 * tokenizers.counter("o200k")(SYS_HI)
    tip = next(a for a in s["advice"] if a["kind"] == "template")
    assert 0 < tip["tokens"] < row["tokens"] * row["sends"]
    assert f"about {row['tokens']:,} tokens each" in tip["detail"]


def test_system_prompt_sent_to_two_tokenizers_is_averaged(led):
    _fill(led, 10, "gpt-4o", HINDI, system=SYS_HI)
    alone = led.summary(days=7, prices={})["templates"][0]["tokens"]
    _fill(led, 10, "gpt-4", HINDI, system=SYS_HI)
    s = led.summary(days=7, prices={})
    row = s["templates"][0]
    assert len(s["templates"]) == 1 and row["sends"] == 20
    assert row["tokenizers"] == ["cl100k", "o200k"]
    on_gpt4 = alone * measure.ratio("hin_Deva", "cl100k") / measure.ratio("hin_Deva", "o200k")
    assert row["tokens"] == pytest.approx((alone + on_gpt4) / 2, abs=1)
    tip = next(x for x in s["advice"] if x["kind"] == "template")
    assert "on cl100k and o200k, on average" in tip["detail"]
    # 0.7.0 priced every send as if it went to the first model
    english = alone / measure.ratio("hin_Deva", "o200k")
    assert tip["tokens"] == pytest.approx(10 * (alone - english) + 10 * (on_gpt4 - english), rel=0.02)


def test_english_system_prompt_count_is_unchanged(led):
    sys_en = "You are a helpful support agent. Answer briefly. " * 6
    _fill(led, 6, "gpt-4", HINDI, system=sys_en)
    row = led.summary(days=7, prices={})["templates"][0]
    assert row["tokens"] == tokenizers.counter("o200k")(sys_en)


def test_window_excludes_old_calls(led):
    _fill(led, 3, days_ago=40)
    _fill(led, 2)
    assert led.summary(days=7, prices={})["total"]["calls"] == 2
    assert led.summary(days=60, prices={})["total"]["calls"] == 5


def test_report_has_the_sections(led):
    assert "No calls recorded" in report.render(led.summary(prices={}))
    _fill(led, 15, "gpt-4", TAMIL)
    md = report.render(led.summary(prices={}))
    for part in ("## Summary", "## By language", "## By model", "## What to change", "## Method", "Tamil"):
        assert part in md


def test_advice_on_empty_summary(led):
    assert advice.build(led.summary(prices={})) == []


def test_demo_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("YAPTAX_CONFIG_DIR", str(tmp_path))
    d = demo.build(calls=60)
    s = d.summary(prices={})
    assert s["total"]["calls"] == 60 and s["total"]["tax_share"] > 0.1
    assert demo.build(calls=10).summary(prices={})["total"]["calls"] == 10  # rebuilt, not appended


# ---------------------------------------------------------------- dashboard and proxy

def test_web_routes(led):
    _fill(led, 5)
    st, ctype, body = web.handle("/api/summary", {"days": "7", "apps": "1"}, led, extra={"demo": True})
    s = json.loads(body)
    assert st == 200 and s["total"]["calls"] == 5 and s["demo"] is True and s["apps_all"] == ["(no label)"]
    assert web.handle("/", {}, led)[2].startswith(b"<!doctype html>")
    assert b"# Language Tax Report" in web.handle("/report.md", {"days": "bad"}, led)[2]
    assert web.handle("/nope", {}, led)[0] == 404


def _upstream():
    seen = []

    def handler(request: httpx.Request):
        seen.append(request)
        body = json.loads(request.content or b"{}")
        if request.url.path.endswith("/v1/messages"):
            return httpx.Response(200, json={"model": "claude-x", "content": [{"type": "text", "text": TAMIL}],
                                             "usage": {"input_tokens": 30, "output_tokens": 9}})
        if body.get("stream"):
            sse = (f'data: {json.dumps({"model": "gpt-4o", "choices": [{"delta": {"content": HINDI}}]})}\n\n'
                   f'data: {json.dumps({"model": "gpt-4o", "choices": [], "usage": {"prompt_tokens": 21, "completion_tokens": 7}})}\n\n'
                   "data: [DONE]\n\n")
            return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, json={"model": "gpt-4o", "choices": [{"message": {"content": HINDI}}],
                                         "usage": {"prompt_tokens": 25, "completion_tokens": 8}})
    return seen, httpx.MockTransport(handler)


@pytest.mark.anyio
async def test_proxy_passes_through_and_records(led):
    from yaptax.monitor.proxy import create_app

    seen, transport = _upstream()
    app = create_app(led, "http://up/v1", "http://anth", transport=transport)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://mon") as c:
        msg = {"model": "gpt-4o", "messages": [{"role": "user", "content": HINDI}]}
        r = await c.post("/v1/chat/completions", json=msg,
                         headers={"Authorization": "Bearer sk-test", "x-yaptax-app": "bot", "x-yaptax-lang": "hi"})
        assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == HINDI
        r = await c.post("/v1/chat/completions", json={**msg, "stream": True})
        assert "[DONE]" in r.text
        r = await c.post("/anthropic/v1/messages", json={"model": "claude-x", "max_tokens": 50,
                                                         "messages": [{"role": "user", "content": TAMIL}]},
                         headers={"x-api-key": "k", "anthropic-version": "2023-06-01"})
        assert r.json()["usage"]["input_tokens"] == 30
        assert (await c.get("/v1/models")).status_code == 200
        assert (await c.get("/api/summary")).status_code == 200
    first = seen[0]
    assert str(first.url) == "http://up/v1/chat/completions"
    assert first.headers["authorization"] == "Bearer sk-test"
    assert "x-yaptax-app" not in first.headers and "x-yaptax-lang" not in first.headers
    assert str(seen[2].url) == "http://anth/v1/messages" and seen[2].headers["x-api-key"] == "k"
    led.flush()
    rows = sorted(led.rows(), key=lambda r: r["ts"])
    assert [r["prompt_tokens"] for r in rows] == [25, 21, 30]  # /v1/models is forwarded but not recorded
    assert rows[0]["app"] == "bot" and rows[0]["lang_source"] == "hint" and rows[1]["streamed"] == 1
    assert rows[2]["provider"] == "anthropic" and rows[2]["lang"] == "tam_Taml"


@pytest.mark.anyio
async def test_proxy_reports_unreachable_upstream(led):
    from yaptax.monitor.proxy import create_app

    def down(request):
        raise httpx.ConnectError("no route")

    app = create_app(led, "http://up/v1", transport=httpx.MockTransport(down))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://mon") as c:
        r = await c.post("/v1/chat/completions", json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 502 and "could not reach" in r.json()["error"]["message"]
    led.flush()
    assert [x["status"] for x in led.rows()] == [502]


# ---------------------------------------------------------------- CLI

def test_cli_price_report_clear(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("YAPTAX_PRICES", str(tmp_path / "prices.json"))
    db = tmp_path / "l.db"
    assert cli.main(["monitor", "price", "gpt-4", "30", "60"]) == 0
    assert cli.main(["monitor", "price", "gpt-4", "x"]) == 2
    assert cli.main(["monitor", "prices"]) == 0
    assert "gpt-4" in capsys.readouterr().out
    _fill(Ledger(db), 4)
    out = tmp_path / "r.md"
    assert cli.main(["monitor", "report", "--ledger", str(db), "--out", str(out)]) == 0
    assert "Spend:" in out.read_text(encoding="utf-8")
    assert cli.main(["monitor", "clear", "--ledger", str(db)]) == 2
    assert cli.main(["monitor", "clear", "--ledger", str(db), "--yes"]) == 0
    assert Ledger(db).rows() == []


def test_mcp_language_tax_report(tmp_path, monkeypatch):
    from yaptax import mcp_server

    monkeypatch.setenv("YAPTAX_LEDGER", str(tmp_path / "l.db"))
    assert mcp_server.language_tax_report()["calls"] == 0
    _fill(Ledger(tmp_path / "l.db"), 6, "gpt-4", TAMIL)
    r = mcp_server.language_tax_report(days=7)
    assert r["calls"] == 6 and r["languages"][0]["language"] == "Tamil"
    assert "## By language" in r["report_markdown"] and r["what_to_change"]


# ---------------------------------------------------------------- access token and combining servers

def test_web_token_check(led):
    assert web.respond("/api/summary", {}, {}, led)[0] == 200  # no token set: open, as on 127.0.0.1
    assert web.respond("/api/summary", {}, {}, led, token="s3cret")[0] == 401
    assert web.respond("/", {}, {}, led, token="s3cret")[0] == 401
    assert web.respond("/health", {}, {}, led, token="s3cret")[0] == 200
    assert web.respond("/api/summary", {}, {"X-Yaptax-Token": "s3cret"}, led, token="s3cret")[0] == 200
    assert web.respond("/api/summary", {}, {"x-yaptax-token": "wrong"}, led, token="s3cret")[0] == 401
    status, _, _, more = web.respond("/", {"token": "s3cret"}, {}, led, token="s3cret")
    assert status == 303 and "yaptax_token=s3cret" in more["Set-Cookie"] and "HttpOnly" in more["Set-Cookie"]
    assert web.respond("/report.md", {}, {"cookie": "a=b; yaptax_token=s3cret"}, led, token="s3cret")[0] == 200


@pytest.mark.anyio
async def test_proxy_token(led):
    from yaptax.monitor.proxy import create_app

    seen, transport = _upstream()
    app = create_app(led, "http://up/v1", "http://anth", transport=transport, token="s3cret")
    msg = {"model": "gpt-4o", "messages": [{"role": "user", "content": HINDI}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://mon") as c:
        assert (await c.post("/v1/chat/completions", json=msg)).status_code == 401
        assert (await c.get("/api/summary")).status_code == 401
        assert (await c.get("/health")).status_code == 200
        r = await c.post("/v1/chat/completions", json=msg, headers={"x-yaptax-token": "s3cret"})
        assert r.status_code == 200
        r = await c.post("/t/s3cret/v1/chat/completions", json=msg)
        assert r.status_code == 200
        assert (await c.post("/t/nope/v1/chat/completions", json=msg)).status_code == 401
        assert (await c.get("/api/summary", headers={"x-yaptax-token": "s3cret"})).status_code == 200
    assert len(seen) == 2 and all("x-yaptax-token" not in s.headers for s in seen)


def test_export_and_combine_servers(tmp_path, capsys):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    _fill(Ledger(a), 3, "gpt-4", TAMIL)
    _fill(Ledger(b), 5, "gpt-4o", HINDI)
    ex = tmp_path / "b.jsonl"
    assert cli.main(["monitor", "export", "--ledger", str(b), "--out", str(ex)]) == 0
    lines = ex.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5 and set(json.loads(lines[0])) == set(L.COLUMNS)
    both = L.combine([a, ex])
    assert len(both.rows()) == 8
    assert {r["name"] for r in both.summary()["languages"]} >= {"Tamil", "Hindi"}
    out = tmp_path / "r.md"
    assert cli.main(["monitor", "report", "--ledger", str(a), "--ledger", str(ex), "--out", str(out)]) == 0
    md = out.read_text(encoding="utf-8")
    assert "Tamil" in md and "Hindi" in md
    assert cli.main(["monitor", "report", "--ledger", str(tmp_path / "missing.db")]) in (0, 2)
    assert cli.main(["monitor", "report", "--ledger", str(a), "--ledger", str(tmp_path / "nope.jsonl")]) == 2
    assert cli.main(["monitor", "clear", "--ledger", str(a), "--ledger", str(ex), "--yes"]) == 2
    assert cli.main(["monitor", "export", "--ledger", str(a)]) == 2
