"""Autopilot: assignment, background checks, stopping, export and the savings proof. In-process, no network."""

import json
import math
import random

import httpx
import pytest

from yaptax import proof
from yaptax.cli import main
from yaptax.router import autopilot, config
from yaptax.router.mock import create_mock
from yaptax.router.server import create_app
from yaptax.router.store import Store



@pytest.fixture
def anyio_backend():
    return "asyncio"      # the router runs on uvicorn, which is asyncio only


HINDI = "मेरा ऑर्डर कहाँ है? मुझे अपने पैसे वापस चाहिए। ग्राहक संख्या {}"
HIN = "hin_Deva"


def policy(**e):
    entry = {"model": "gpt", "exposure": 0.5, "check": 0.0, **e}
    return {"schema": 1, "id": "p1", "baseline": "qwen", "languages": {HIN: entry}}


def cfg_dict(tmp_path, pol, **ap):
    f = tmp_path / "policy.json"
    f.write_text(json.dumps(pol), encoding="utf-8")
    price = {"base_url": "http://mock/v1", "input_per_million": 1, "output_per_million": 2}
    return {"baseline": "qwen", "autopilot": {"policy": str(f), "judge": "judge", "max_check_share": 1.0, **ap},
            "models": [{"name": "qwen", "tokenizer": "qwen3", **price}, {"name": "gpt", "tokenizer": "o200k", **price},
                       {"name": "judge", "tokenizer": "o200k", **price}]}


class Provider(httpx.AsyncBaseTransport):
    """The mock provider, with a judge whose vote and a candidate whose answer can be set."""

    def __init__(self, cfg, vote="TIE", candidate=None, fail=None):
        self.mock = httpx.ASGITransport(app=create_mock(cfg, fail=fail))
        self.vote, self.candidate, self.seen = vote, candidate, []

    async def handle_async_request(self, request):
        body = json.loads(await request.aread())
        self.seen.append(body)
        text = {"judge": self.vote, "gpt": self.candidate}.get(body["model"])
        if callable(text):
            text = text(body)
        if text is not None and not body.get("stream"):
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text}}],
                                             "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        return await self.mock.handle_async_request(request)


def make(tmp_path, pol, provider=None, **ap):
    cfg = config.from_dict(cfg_dict(tmp_path, pol, **ap))
    store = Store(":memory:")
    p = Provider(cfg, **(provider or {}))
    return create_app(cfg, store=store, transport=p), store, p, cfg


def body(i=0, **extra):
    return {"model": "yaptax-auto", "messages": [{"role": "system", "content": "Be brief."},
                                                 {"role": "user", "content": HINDI.format(i)}], **extra}


def http(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router")


async def send(app, n, **extra):
    got = []
    async with http(app) as c:
        for i in range(n):
            r = await c.post("/v1/chat/completions", json=body(i, **extra))
            assert r.status_code == 200
            got.append(r.headers["x-yaptax-model"])
            await app.state.autopilot.drain()
    return got


@pytest.mark.anyio
async def test_exposure_splits_by_chance_and_both_groups_are_recorded(tmp_path):
    app, store, _, cfg = make(tmp_path, policy())
    got = await send(app, 200)
    assert 70 < got.count("gpt") < 130 and set(got) == {"gpt", "qwen"}
    cells = {c["arm"]: c for c in autopilot.export(cfg, store)["cells"]}
    assert cells["treat"]["n"] == got.count("gpt") and cells["hold"]["n"] == got.count("qwen")
    assert cells["hold"]["x"] > 0 and cells["hold"]["yy"] > 0


@pytest.mark.anyio
async def test_a_conversation_keeps_its_model(tmp_path):
    app, store, _, _ = make(tmp_path, policy())
    async with http(app) as c:
        for i in range(12):
            first = body(i)
            a = await c.post("/v1/chat/completions", json=first)
            more = {**first, "messages": first["messages"] + [{"role": "assistant", "content": "ok"},
                                                              {"role": "user", "content": "thanks, and in English?"}]}
            b = await c.post("/v1/chat/completions", json=more)
            assert a.headers["x-yaptax-model"] == b.headers["x-yaptax-model"]
        same = {(await c.post("/v1/chat/completions", json=body(i), headers={"x-yaptax-conversation": "abc"}))
                .headers["x-yaptax-model"] for i in range(12)}
    assert len(same) == 1
    rows = store.ap_export()["cells"]
    assert sum(r["n"] for r in rows) == 13 and sum(r["requests"] for r in rows) == 36


@pytest.mark.anyio
async def test_exposure_zero_never_shows_a_user_the_new_model_but_still_checks_it(tmp_path):
    app, store, p, _ = make(tmp_path, policy(exposure=0.0, check=1.0))
    assert set(await send(app, 20)) == {"qwen"}
    c = store.ap_export()["checks"][0]
    assert (c["judged"], c["good"], c["dropped"]) == (20, 20, 0)
    assert c["check_cost"] > 0 and c["base_cost"] > c["cand_cost"] > 0


@pytest.mark.anyio
async def test_one_check_per_conversation(tmp_path):
    app, store, _, _ = make(tmp_path, policy(exposure=0.0, check=1.0))
    async with http(app) as c:
        for _ in range(5):
            await c.post("/v1/chat/completions", json=body(1))
            await app.state.autopilot.drain()
    assert store.ap_export()["checks"][0]["judged"] == 1


@pytest.mark.anyio
@pytest.mark.parametrize("vote,candidate,judged,good", [
    ("TIE", None, 6, 6),
    ("A", None, 6, 0),                       # always the first answer: position bias is not a pass
    ("no idea", None, 0, 0),                 # a judge that does not vote is not evidence
    ("TIE", "Your order is on the way.", 6, 0),   # Hindi question, English answer
    ("TIE", "", 6, 0),                       # no answer
])
async def test_what_counts_as_a_good_answer(tmp_path, vote, candidate, judged, good):
    app, store, _, _ = make(tmp_path, policy(exposure=0.0, check=1.0, stop=[]), {"vote": vote, "candidate": candidate})
    await send(app, 6)
    c = store.ap_export()["checks"][0]
    assert (c["judged"], c["good"]) == (judged, good)


@pytest.mark.anyio
async def test_bad_answers_stop_the_model_at_once_and_a_newer_policy_can_retry(tmp_path):
    import os
    import time

    app, store, _, cfg = make(tmp_path, policy(exposure=1.0, check=1.0, stop=[[5, 2]]), {"vote": "A"})
    got = await send(app, 40)
    served = got.count("gpt")
    assert 5 <= served < 30 and got == ["gpt"] * served + ["qwen"] * (40 - served)   # never comes back
    e = store.ap_export()
    assert e["checks"][0]["judged"] == 5 and e["halts"][0]["model"] == "gpt"         # stopped on the fifth verdict
    again = Store(":memory:")   # a restart must not forget the stop
    again._db = store._db
    assert autopilot.Autopilot(cfg, again)._stopped(HIN, autopilot.Entry("gpt"))
    f = tmp_path / "policy.json"
    stale = {**policy(exposure=1.0), "id": "p2", "based_on": time.time() - 3600}   # planned before the stop
    f.write_text(json.dumps(stale), encoding="utf-8")
    assert autopilot.Autopilot(cfg, store)._stopped(HIN, autopilot.Entry("gpt"))
    f.write_text(json.dumps({**stale, "based_on": time.time() + 1}), encoding="utf-8")
    os.utime(f)
    assert not autopilot.Autopilot(cfg, store)._stopped(HIN, autopilot.Entry("gpt"))


@pytest.mark.anyio
async def test_a_policy_without_a_stop_rule_still_stops_a_bad_model(tmp_path):
    app, store, _, _ = make(tmp_path, policy(exposure=1.0, check=1.0), {"vote": "A"})
    got = await send(app, 40)
    assert store.ap_export()["halts"][0]["model"] == "gpt" and got[-1] == "qwen"


def test_the_stop_rule_when_it_is_missing_empty_or_given(tmp_path):
    cfg = config.from_dict(cfg_dict(tmp_path, policy()))
    tools = HIN + proof.WITH_TOOLS

    def stop(lang, **e):
        d = {"schema": 1, "languages": {lang: {"model": "gpt", "check": 0.1, **e}}}
        return autopilot.parse_policy(d, cfg).languages[lang].stop

    assert stop(HIN) == autopilot.STOP and stop(tools) == autopilot.STOP_TOOLS
    assert stop(HIN, stop=[]) == () and stop(tools, stop=[]) == ()      # switched off on purpose
    assert stop(HIN, stop=[[7, 3]]) == ((7, 3),)


@pytest.mark.anyio
async def test_check_budget_is_respected(tmp_path):
    app, store, _, _ = make(tmp_path, policy(exposure=0.0, check=1.0), max_check_share=0.2)
    await send(app, 40)
    e = store.ap_export()
    spent, checks = sum(c["y"] for c in e["cells"]), e["checks"][0]["check_cost"]
    one = checks / e["checks"][0]["judged"]
    assert 0 < e["checks"][0]["judged"] < 40 and checks <= 0.2 * spent + one


@pytest.mark.anyio
async def test_fixed_formats_stay_on_the_baseline_and_out_of_the_numbers(tmp_path):
    app, store, _, _ = make(tmp_path, policy(exposure=1.0))      # chats with tools: see test_autopilot_tools.py
    assert set(await send(app, 3, response_format={"type": "json_object"})) == {"qwen"}
    assert store.ap_export()["cells"] == []


@pytest.mark.anyio
async def test_streaming_is_measured_and_checked(tmp_path):
    app, store, _, _ = make(tmp_path, policy(exposure=1.0, check=1.0))
    async with http(app) as c:
        r = await c.post("/v1/chat/completions", json=body(3, stream=True))
        assert "[DONE]" in r.text
    await app.state.autopilot.drain()
    e = store.ap_export()
    assert e["cells"][0]["arm"] == "treat" and e["cells"][0]["y"] > 0 and e["checks"][0]["good"] == 1


@pytest.mark.anyio
async def test_an_outage_is_not_a_bad_answer(tmp_path):
    app, store, _, _ = make(tmp_path, policy(exposure=0.0, check=1.0, stop=[[3, 1]]), {"fail": {"gpt"}})
    await send(app, 8)
    c = store.ap_export()["checks"][0]
    assert (c["judged"], c["dropped"]) == (0, 8) and store.ap_halts() == {}


@pytest.mark.anyio
async def test_half_an_answer_is_not_judged(tmp_path):
    """The user closed the page, or the provider hung up: the stream never reached its end."""
    class Cut(Provider):
        async def handle_async_request(self, request):
            r = await super().handle_async_request(request)
            if not self.seen[-1].get("stream"):
                return r
            whole = (await r.aread()).decode()
            return httpx.Response(200, text=whole[:whole.index("data: [DONE]")][: len(whole) // 2])

    cfg = config.from_dict(cfg_dict(tmp_path, policy(exposure=1.0, check=1.0)))
    store = Store(":memory:")
    app = create_app(cfg, store=store, transport=Cut(cfg))
    await send(app, 3, stream=True)
    e = store.ap_export()
    assert e["checks"] == [] and sum(c["n"] for c in e["cells"]) == 3      # the cost still counts


@pytest.mark.anyio
async def test_a_model_that_is_down_costs_its_own_group(tmp_path):
    app, store, _, _ = make(tmp_path, policy(exposure=1.0), {"fail": {"gpt"}})
    assert set(await send(app, 3)) == {"qwen"}            # users still get answers
    c = store.ap_export()["cells"]
    assert [x["arm"] for x in c] == ["treat"] and c[0]["y"] > 0


@pytest.mark.anyio
async def test_without_autopilot_the_router_is_unchanged(tmp_path):
    d = cfg_dict(tmp_path, policy())
    del d["autopilot"]
    cfg = config.from_dict(d)
    store = Store(":memory:")
    app = create_app(cfg, store=store, transport=Provider(cfg))
    assert set(await send(app, 5)) == {"gpt"}             # cheapest per language, as before
    assert store.ap_export()["cells"] == []


def test_a_policy_can_not_add_models_or_break_the_router(tmp_path):
    cfg = config.from_dict({**cfg_dict(tmp_path, policy()), "languages": {HIN: {"deny": ["gpt"]}}})
    p = autopilot.parse_policy({"schema": 1, "languages": {HIN: {"model": "gpt", "exposure": 1},
                                                           "tam_Taml": {"model": "evil", "exposure": 1}}}, cfg)
    assert p.languages == {} and len(p.notes) == 2
    for bad in ({"schema": 2}, {"schema": 1, "baseline": "other"},
                {"schema": 1, "languages": {HIN: {"model": "judge", "exposure": 1.5}}}):
        with pytest.raises(autopilot.PolicyError):
            autopilot.parse_policy(bad, cfg)
    f = tmp_path / "policy.json"
    a = autopilot.Autopilot(config.from_dict(cfg_dict(tmp_path, policy())), Store(":memory:"))
    f.write_text("{broken", encoding="utf-8")
    a._mtime = None
    a.refresh(force=True)
    assert a.policy.id == "p1" and "JSON" in a.error      # the working policy stays


@pytest.mark.anyio
@pytest.mark.parametrize("deny,may_see", [(["qwen"], {"gpt", "judge"}), (["judge"], {"gpt", "qwen"}), (["gpt"], {"qwen", "judge"})])
async def test_deny_rules_hold_for_the_control_group_and_the_judge(tmp_path, deny, may_see):
    d = {**cfg_dict(tmp_path, policy(check=1.0)), "languages": {HIN: {"deny": deny}}}
    cfg = config.from_dict(d)
    p = Provider(cfg)
    app = create_app(cfg, store=Store(":memory:"), transport=p)
    await send(app, 15)
    assert {b["model"] for b in p.seen} <= may_see


@pytest.mark.anyio
async def test_a_chat_that_changes_language_still_follows_the_rules(tmp_path):
    d = {**cfg_dict(tmp_path, policy(exposure=1.0, check=1.0)), "languages": {"tam_Taml": {"deny": ["gpt", "judge"]}}}
    cfg = config.from_dict(d)
    p = Provider(cfg)
    app = create_app(cfg, store=Store(":memory:"), transport=p)
    async with http(app) as c:
        h = {"x-yaptax-conversation": "one"}
        a = await c.post("/v1/chat/completions", json=body(1), headers={**h, "x-yaptax-lang": "hi"})
        await app.state.autopilot.drain()
        before = len(p.seen)
        b = await c.post("/v1/chat/completions", json=body(1), headers={**h, "x-yaptax-lang": "ta"})
        await app.state.autopilot.drain()
    assert a.headers["x-yaptax-model"] == "gpt" and b.headers["x-yaptax-model"] == "qwen"
    assert {x["model"] for x in p.seen[before:]} == {"qwen"}


def test_an_expired_policy_returns_to_the_baseline():
    p = autopilot.Policy("x", {HIN: autopilot.Entry("gpt", 1.0)}, expires=1000.0)
    assert p.entry(HIN, now=999) and p.entry(HIN, now=1001) is None


@pytest.mark.anyio
async def test_export_holds_no_text_and_no_identifiers(tmp_path):
    app, store, _, cfg = make(tmp_path, policy(check=1.0))
    await send(app, 10, user="customer-42")
    out = json.dumps(autopilot.export(cfg, store), ensure_ascii=False)
    units = [r["unit"] for r in store._rows("SELECT unit FROM ap_units")]
    assert "ऑर्डर" not in out and "customer-42" not in out and store.ap_salt() not in out
    assert not any(u in out for u in units) and "http" not in out


# --- the proof -----------------------------------------------------------------------------------------------------

def world(n=4000, saving=0.3, hold=0.3, seed=1, model="gpt"):
    r = random.Random(seed)
    arms = {"treat": [], "hold": []}
    for _ in range(n):
        x = r.lognormvariate(0, 1)
        arm = "hold" if r.random() < hold else "treat"
        arms[arm].append((x * r.lognormvariate(0, 0.4) * (1 if arm == "hold" else 1 - saving), x))
    return {"baseline": "qwen", "checks": [], "cells": [
        {"lang": HIN, "model": model, "epoch": "e", "arm": a, "requests": len(v), **proof.Sums.of(v).to_dict()}
        for a, v in arms.items()]}


def test_the_proof_finds_a_real_saving_and_never_claims_more():
    p = proof.prove(world())
    assert p.low < p.saving < p.high and abs(p.share - 0.3) < 0.06
    assert 0 < p.proven == pytest.approx(p.low)


def test_no_saving_means_nothing_proven():
    assert all(proof.prove(world(saving=0.0, seed=s)).proven == 0 for s in range(20))
    assert proof.prove(world(saving=-0.3)).high < 0


def test_the_cost_of_checks_comes_off_the_proven_saving():
    w = world()
    before = proof.prove(w).proven
    w["checks"] = [{"lang": HIN, "model": "gpt", "judged": 5, "good": 5, "check_cost": 100.0}]
    assert proof.prove(w).proven == pytest.approx(before - 100)


def test_too_few_conversations_is_no_claim():
    p = proof.prove(world(n=150))
    assert not p.claimable and p.proven == 0 and "Nothing proven yet" in proof.receipt(world(n=150))


def test_different_splits_are_never_pooled():
    """Cheap month mostly switched, dear month mostly held: pooling would invent a saving."""
    def cell(epoch, arm, n, cost):
        return {"lang": HIN, "model": "gpt", "epoch": epoch, "arm": arm, "requests": n,
                **proof.Sums.of([(cost + (i % 5) * .01, 1 + (i % 7) * .01) for i in range(n)]).to_dict()}
    cells = [cell("a", "treat", 900, 1), cell("a", "hold", 150, 1), cell("b", "treat", 150, 3), cell("b", "hold", 900, 3)]
    p = proof.prove({"baseline": "q", "cells": cells})
    assert abs(p.saving) < 5 and p.proven == 0


def test_adjusting_for_the_expected_cost_sharpens_the_range():
    w = world()
    blind = {**w, "cells": [{**c, "x": 0.0, "xx": 0.0, "xy": 0.0} for c in w["cells"]]}
    a, b = proof.prove(w), proof.prove(blind)
    assert (a.high - a.low) < 0.7 * (b.high - b.low)


def test_width_is_wider_than_an_ordinary_interval_and_finite():
    assert all(math.isfinite(proof.width(n)) and proof.width(n) > 2.8 for n in (200, 5000, 10**6))


@pytest.mark.parametrize("tools", [False, True])
def test_the_demo_gives_the_same_result_every_time(tools):
    from yaptax.router import autopilot_demo

    def counts(seed):
        c = autopilot_demo.run(conversations=90, seed=seed, out=lambda _: None, tools=tools)
        return [c["cells"], c["checks"], [h["model"] for h in c["halts"]]]

    assert counts(5) == counts(5) != counts(6)


def test_the_demo_stops_the_broken_model_and_proves_the_good_one(capsys):
    from yaptax.router import autopilot_demo

    lines = []
    counts = autopilot_demo.run(out=lines.append)
    assert [h["model"] for h in counts["halts"]] == ["cheap-b"]
    assert any("out for Tamil" in x for x in lines)
    assert not any(c["arm"] == "treat" for c in counts["cells"] if c["lang"] == "tam_Taml")   # no user saw it
    p = proof.prove(counts, lang=HIN)
    assert 0 < p.proven < p.saving and proof.prove(counts, lang="tam_Taml").proven == 0


def test_cli_init_export_prove(tmp_path, capsys, monkeypatch):
    toml = tmp_path / "router.toml"
    db = (tmp_path / "r.db").as_posix()
    toml.write_text(f'baseline = "qwen"\ndatabase = "{db}"\n[autopilot]\npolicy = "policy.json"\n' + "".join(
        f'[[models]]\nname = "{n}"\nbase_url = "http://x/v1"\ntokenizer = "{t}"\ninput_per_million = 1\n'
        f'output_per_million = 2\n' for n, t in (("qwen", "qwen3"), ("gpt", "o200k"))), encoding="utf-8")
    pol = tmp_path / "policy.json"
    assert main(["autopilot", "init", "--config", str(toml), "--lang", "hi", "--model", "gpt", "--out", str(pol)]) == 0
    assert autopilot.load_policy(pol, config.load(toml)).languages[HIN].exposure == 0
    assert main(["autopilot", "init", "--config", str(toml), "--lang", "hi", "--model", "nope"]) == 2
    assert main(["autopilot", "init", "--config", str(toml), "--lang", "hi"]) == 2
    assert main(["autopilot", "init", "--config", str(toml), "--out", str(tmp_path / "count.json")]) == 0
    assert autopilot.load_policy(tmp_path / "count.json", config.load(toml)).languages == {}
    assert main(["autopilot", "export", "--config", str(toml)]) == 1        # router never ran
    f1, f2 = tmp_path / "a.json", tmp_path / "b.json"
    for f, s in ((f1, 1), (f2, 2)):
        f.write_text(json.dumps({**world(seed=s), "models": {}, "allowed": {}}), encoding="utf-8")
    capsys.readouterr()
    assert main(["autopilot", "prove", str(f1), str(f2)]) == 0
    out = capsys.readouterr().out
    assert "Proven saving: $" in out and "| Hindi | gpt |" in out
