"""0.5: slim, providers, Claude adapter, Claude/Gemini counters, token_ratios, opt-in usage counts. No network."""

import json
from types import SimpleNamespace

import httpx
import pytest

from yaptax import cli, providers, slim, tokenizers, usage
from yaptax.router import anthropic_adapter, config, engine
from yaptax.router.mock import create_mock
from yaptax.router.server import create_app
from yaptax.router.store import Store

HINDI = "मेरा ऑर्डर कहाँ है? मुझे अपने पैसे वापस चाहिए।"


# ---------- slim ----------

def test_slim_unescapes_json_and_saves_tokens():
    escaped = json.dumps({"reply": HINDI, "items": [1, 2, 3]}, indent=2)  # \uXXXX escapes, padding
    out = slim.slim_text(escaped)
    assert json.loads(out) == json.loads(escaped)            # same data
    assert HINDI in out and "\\u" not in out
    count = tokenizers.counter("o200k")
    assert count(out) < count(escaped) / 2


def test_slim_keeps_code_indentation_joiners_and_json_string_spaces():
    text = "Fix this:\n```py\ndef f():\n    return  1\n```\n\n\n\nThanks   a lot  ​"
    out = slim.slim_text(text)
    assert "    return  1" in out              # inside a fence: untouched
    assert "Thanks a lot" in out and "​" not in out and "\n\n\n" not in out
    assert slim.slim_text("क्‍ष") == "क्‍ष"  # zero-width joiner kept (Indic conjuncts, emoji)
    assert json.loads(slim.slim_text('{"a": "two  spaces"}')) == {"a": "two  spaces"}


def test_slim_messages_only_touches_text():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "hi   there"},
                                         {"type": "image_url", "image_url": {"url": "http://x/y.png"}}]}]
    out = slim.slim_messages(msgs)
    assert out[0]["content"][0]["text"] == "hi there" and out[0]["content"][1] == msgs[0]["content"][1]
    assert msgs[0]["content"][0]["text"] == "hi   there"  # original not mutated


def test_slim_tip_for_non_english_system_prompt():
    system = "आप एक सहायक हैं। ग्राहक की भाषा में छोटा और साफ़ उत्तर दें। " * 5
    rep = slim.analyse([(system + "\n" + HINDI, system)] * 3)
    tips = slim.tips(rep)
    assert any("Hindi" in t and "English" in t for t in tips)


def test_slim_cli_writes_a_copy(tmp_path, capsys):
    src = tmp_path / "p.jsonl"
    src.write_text(json.dumps({"messages": [{"role": "user", "content": json.dumps({"q": HINDI})}]}) + "\n",
                   encoding="utf-8")
    out = tmp_path / "s.jsonl"
    assert cli.main(["slim", str(src), "--out", str(out)]) == 0
    row = json.loads(out.read_text(encoding="utf-8"))
    assert HINDI in row["messages"][0]["content"]
    assert "fewer" in capsys.readouterr().out


# ---------- providers ----------

def test_provider_config_parses_once_prices_are_set():
    toml = providers.router_toml(["openai", "anthropic", "gemini"]).replace("= 0.0", "= 1.0")
    cfg = config.from_dict(config.tomllib.loads(toml))
    assert cfg.baseline == "openai" and cfg.slim
    assert cfg.models["claude"].provider == "anthropic" and cfg.models["claude"].prompt_cache
    assert cfg.models["gemini"].base_url.endswith("/openai")
    with pytest.raises(KeyError):
        providers.resolve("nope")


# ---------- token_ratios in the engine ----------

def test_token_ratios_change_the_estimate():
    base = {"name": "c", "base_url": "http://x", "tokenizer": "claude", "input_per_million": 1, "output_per_million": 1}
    plain = config.from_dict({"models": [base]}).models["c"]
    tuned = config.from_dict({"models": [{**base, "token_ratios": {"hin_Deva": 2.0}}]}).models["c"]
    n_plain = engine.count_tokens(HINDI, "claude", "hin_Deva", plain)[0]
    n_tuned = engine.count_tokens(HINDI, "claude", "hin_Deva", tuned)[0]
    assert n_tuned == pytest.approx(2 * tokenizers.counter("o200k")(HINDI), abs=1)
    assert n_plain == tokenizers.counter("o200k")(HINDI)  # no Index ratio for claude: falls back to o200k
    with pytest.raises(config.ConfigError):
        config.from_dict({"models": [{**base, "provider": "bedrock"}]})


# ---------- Claude adapter ----------

def test_to_anthropic_converts_system_tools_and_drops_sampling():
    body = {"messages": [{"role": "system", "content": "Be brief."},
                         {"role": "user", "content": "weather?"},
                         {"role": "assistant", "content": None, "tool_calls": [
                             {"id": "t1", "type": "function", "function": {"name": "w", "arguments": '{"c":"Pune"}'}}]},
                         {"role": "tool", "tool_call_id": "t1", "content": "31C"}],
            "tools": [{"type": "function", "function": {"name": "w", "parameters": {"type": "object"}}}],
            "temperature": 0.7, "max_tokens": 50, "stop": "END", "reasoning_effort": "low"}
    p = anthropic_adapter.to_anthropic(body, "claude-opus-5-5", prompt_cache=True)
    assert p["system"] == "Be brief." and p["max_tokens"] == 50 and p["stop_sequences"] == ["END"]
    assert "temperature" not in p and p["output_config"] == {"effort": "low"}
    assert p["messages"][1]["content"][0] == {"type": "tool_use", "id": "t1", "name": "w", "input": {"c": "Pune"}}
    assert p["messages"][2]["content"][0]["type"] == "tool_result"
    assert p["tools"][0]["input_schema"] == {"type": "object"} and p["cache_control"] == {"type": "ephemeral"}


def test_from_anthropic_maps_usage_and_finish():
    msg = {"id": "msg_1", "content": [{"type": "text", "text": "नमस्ते"}], "stop_reason": "max_tokens",
           "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 90}}
    d = anthropic_adapter.from_anthropic(msg, "claude")
    assert d["choices"][0]["message"]["content"] == "नमस्ते" and d["choices"][0]["finish_reason"] == "length"
    assert d["usage"]["prompt_tokens"] == 100 and d["usage"]["prompt_tokens_details"]["cached_tokens"] == 90


class FakeStream:
    def __init__(self, text):
        self.text = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def __aiter__(self):
        async def gen():
            for ch in self.text:
                yield SimpleNamespace(type="content_block_delta", index=0, delta=SimpleNamespace(type="text_delta",
                                                                                                  text=ch))
        return gen()

    async def get_final_message(self):
        return SimpleNamespace(stop_reason="end_turn",
                               usage={"input_tokens": 12, "output_tokens": len(self.text)})


class FakeClaude:
    def __init__(self):
        self.calls = []
        self.messages = self

    async def create(self, **params):
        self.calls.append(params)
        text = params["messages"][-1]["content"][0]["text"]
        return {"id": "msg_x", "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 7}}

    def stream(self, **params):
        self.calls.append(params)
        return FakeStream("ठीक है")


def claude_app(slim_on=False):
    cfg = config.from_dict({
        "baseline": "qwen", "slim": slim_on,
        "models": [
            {"name": "qwen", "base_url": "http://mock/v1", "tokenizer": "qwen3", "input_per_million": 1,
             "output_per_million": 2},
            {"name": "claude", "provider": "anthropic", "base_url": "https://api.anthropic.com",
             "upstream_model": "claude-opus-5-5", "tokenizer": "claude", "input_per_million": 0.5,
             "output_per_million": 1},
        ],
    })
    fake = FakeClaude()
    store = Store(":memory:")
    app = create_app(cfg, store=store, transport=httpx.ASGITransport(app=create_mock(cfg)),
                     anthropic_clients={"claude": fake})
    return app, store, fake


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router")


@pytest.mark.anyio
async def test_router_sends_claude_requests_through_the_adapter():
    app, store, fake = claude_app()
    async with client(app) as c:
        r = await c.post("/v1/chat/completions", json={"model": "yaptax-auto", "temperature": 0.2,
                                                       "messages": [{"role": "user", "content": HINDI}]})
    assert r.status_code == 200 and r.headers["x-yaptax-model"] == "claude"
    assert r.json()["choices"][0]["message"]["content"] == HINDI
    assert fake.calls[0]["model"] == "claude-opus-5-5" and "temperature" not in fake.calls[0]
    assert store.summary()["requests"] == 1


@pytest.mark.anyio
async def test_router_streams_claude_as_openai_chunks():
    app, store, fake = claude_app()
    async with client(app) as c:
        r = await c.post("/v1/chat/completions", json={"model": "claude", "stream": True,
                                                       "messages": [{"role": "user", "content": HINDI}]})
    lines = [ln[5:].strip() for ln in r.text.splitlines() if ln.startswith("data:")]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(x) for x in lines[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
    assert text == "ठीक है" and chunks[-1]["usage"]["completion_tokens"] == len("ठीक है")
    assert store.summary()["requests"] == 1


@pytest.mark.anyio
async def test_router_slims_requests_when_enabled():
    app, _, fake = claude_app(slim_on=True)
    padded = json.dumps({"q": HINDI}, indent=4)
    async with client(app) as c:
        r = await c.post("/v1/chat/completions", json={"model": "claude", "messages": [{"role": "user",
                                                                                         "content": padded}]})
    assert int(r.headers["x-yaptax-slim-saved-tokens"]) > 0
    assert fake.calls[0]["messages"][0]["content"][0]["text"] == json.dumps({"q": HINDI}, ensure_ascii=False,
                                                                             separators=(",", ":"))


# ---------- Claude / Gemini counters, sampling, router ratios ----------

def test_measure_with_api_counter_sample_and_router_ratios(monkeypatch):
    tokenizers.counter.cache_clear()
    monkeypatch.setattr(tokenizers, "_claude", lambda model: (lambda s: 2 * tokenizers.counter("o200k")(s)))
    records = [(HINDI, "hi")] * 5 + [("Where is my order? I want my money back.", "en")] * 2
    res = cli.measure(records, ["o200k", "claude"], sample=3)
    assert res["skipped_records"] == 2
    hi = next(r for r in res["languages"] if r["language"] == "hin_Deva")
    assert hi["records"] == 3 and hi["by_tokenizer"]["claude"]["index_ratio"] is None
    snippet = cli.router_ratios(res, ["o200k", "claude"])
    assert "hin_Deva = 2.000" in snippet
    tokenizers.counter.cache_clear()


def test_api_counters_explain_missing_setup(monkeypatch):
    tokenizers.counter.cache_clear()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(tokenizers.TokenizerUnavailable, match="GEMINI_API_KEY"):
        tokenizers.counter("gemini")
    assert tokenizers.split_api("claude:claude-haiku-5-5") == ("claude", "claude-haiku-5-5")
    assert tokenizers.split_api("o200k") is None
    tokenizers.counter.cache_clear()


def test_overhead_is_removed():
    count = tokenizers._with_overhead_removed(lambda s: len(s.split()) + 7)  # 7 framing tokens per call
    assert count("one two three") == 3 and count("   ") == 0


# ---------- opt-in usage counts ----------

@pytest.fixture
def usage_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("YAPTAX_CONFIG_DIR", str(tmp_path))
    for v in ("YAPTAX_TELEMETRY", "DO_NOT_TRACK"):
        monkeypatch.delenv(v, raising=False)
    sent = []
    monkeypatch.setattr(usage, "_send", lambda body: sent.append(body))
    return sent


def test_usage_is_off_by_default_and_sends_nothing(usage_dir):
    assert not usage.enabled()
    usage.record("measure")
    usage.flush()
    assert usage_dir == []


def test_usage_on_sends_only_the_allowed_fields(usage_dir):
    usage.set_enabled(True)
    usage.record("measure")
    usage.record("not-a-command")
    usage.flush()
    assert len(usage_dir) == 1
    assert set(usage_dir[0]) == {"p_install", "p_command", "p_version", "p_os", "p_py"}
    assert usage_dir[0]["p_command"] == "measure"


def test_do_not_track_wins(usage_dir, monkeypatch):
    usage.set_enabled(True)
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    usage.record("measure")
    usage.flush()
    assert usage_dir == [] and not usage.enabled()


def test_turning_off_forgets_the_install_id(usage_dir):
    first = usage.set_enabled(True)["install_id"]
    usage.set_enabled(False)
    assert "install_id" not in usage._read()
    assert usage.set_enabled(True)["install_id"] != first


def test_never_asks_outside_a_terminal(usage_dir, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("asked without a terminal"))
    usage.maybe_ask()  # pytest's stdin is not a TTY and PYTEST_CURRENT_TEST is set
    assert not usage._read().get("asked")


def test_telemetry_command(usage_dir, capsys):
    assert cli.main(["telemetry", "on"]) == 0
    assert "on" in capsys.readouterr().out and usage.enabled()
    assert cli.main(["telemetry", "off"]) == 0 and not usage.enabled()


def test_slim_finds_json_embedded_in_prose():
    order = {"status": "रास्ते में", "note": "two  spaces"}
    text = "Use this order:\n" + json.dumps(order, indent=2) + "\nAnswer   briefly. Not JSON: {x} [ ]"
    out = slim.slim_text(text)
    assert json.dumps(order, ensure_ascii=False, separators=(",", ":")) in out
    assert "Answer briefly." in out and "{x} [ ]" in out


# ---------- 0.5.1: --text and UTF-8 stdin ----------

def test_measure_text_option(capsys):
    assert cli.main(["measure", "--text", HINDI, "--text", "Where is my order?"]) == 0
    out = capsys.readouterr().out
    assert "Hindi (hin_Deva)" in out and "English (eng_Latn)" in out


def test_text_and_file_together_or_neither_is_an_error(tmp_path, capsys):
    f = tmp_path / "p.txt"
    f.write_text(HINDI, encoding="utf-8")
    assert cli.main(["measure", str(f), "--text", HINDI]) == 2
    assert cli.main(["measure"]) == 2
    assert "--text" in capsys.readouterr().err
    assert cli.main(["slim"]) == 2


def test_slim_and_check_take_text(capsys):
    assert cli.main(["slim", "--text", json.dumps({"q": HINDI})]) == 0
    assert "fewer" in capsys.readouterr().out
    assert cli.main(["check", "--text", HINDI]) == 0


def test_stdin_is_read_as_utf8_whatever_the_console_code_page(monkeypatch):
    import io
    raw = ("\ufeff" + HINDI + "\n\nWhere is my order?\n").encode("utf-8")
    fake = io.TextIOWrapper(io.BytesIO(raw), encoding="cp1252")  # a Windows console's default
    monkeypatch.setattr("sys.stdin", fake)
    records = list(cli.read_records("-", None, None))
    assert records == [(HINDI, None), ("Where is my order?", None)]
