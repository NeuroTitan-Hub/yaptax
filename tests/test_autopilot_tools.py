"""Autopilot for chats with tools: what counts as the same call, a broken call, and separate evidence. No network."""

import json
import unicodedata
from types import SimpleNamespace

import httpx
import pytest

from test_autopilot import HIN, HINDI, Provider, cfg_dict, http, policy
from yaptax import proof
from yaptax.cli import main
from yaptax.router import anthropic_adapter, autopilot, config, engine, toolcalls
from yaptax.router.server import create_app
from yaptax.router.store import Store

TOOLS = [{"type": "function", "function": {
    "name": "find_order", "description": "Look up an order by its number",
    "parameters": {"type": "object", "required": ["number"], "properties": {
        "number": {"type": "integer"}, "channel": {"type": "string", "enum": ["web", "shop"]},
        "items": {"type": "array", "items": {"type": "object", "required": ["sku"],
                                             "properties": {"sku": {"type": ["string", "null"]}}}}}}}},
    {"type": "function", "function": {"name": "refund", "description": "Pay the money back", "parameters": {
        "type": "object", "properties": {"number": {"type": "integer"}}, "additionalProperties": False}}}]
WITH_TOOLS = HIN + "+tools"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def call(args, name="find_order"):
    return toolcalls.Call(name, args if isinstance(args, str) else json.dumps(args, ensure_ascii=False))


# --- comparing calls -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("a,b,same", [
    ({"number": 7, "channel": "web"}, '{ "channel":"web", "number":7 }', True),
    ({"number": 7}, {"number": 7.0}, True),
    ({"city": "दिल्ली"}, {"city": " " + unicodedata.normalize("NFD", "दिल्ली")}, True),
    ({}, "", True),
    ({"number": 7}, {"number": 8}, False),
    ({"number": 7}, {"number": "7"}, False),
    ({"on": True}, {"on": 1}, False),
    ({"number": 7}, {"number": 7, "channel": "web"}, False),
    ({"list": [1, 2]}, {"list": [2, 1]}, False),
])
def test_same_call(a, b, same):
    assert toolcalls.same((call(a),), (call(b),)) is same


def test_calls_made_together_have_no_order_but_must_all_be_there():
    a, b = call({"number": 1}), call({"number": 2})
    assert toolcalls.same((a, b), (b, a))
    assert not toolcalls.same((a, b), (a,)) and not toolcalls.same((a, a), (a, b))
    assert not toolcalls.same((a,), (call({"number": 1}, "refund"),))


@pytest.mark.parametrize("args,name,broken", [
    ({"number": 7}, "find_order", False),
    ({"number": 7, "channel": "web", "items": [{"sku": None}, {"sku": "a"}]}, "find_order", False),
    ({"number": 7, "note": "extra"}, "find_order", False),        # the schema does not forbid it
    ({"number": 7.0}, "find_order", False),
    ({}, "refund", False),
    ("", "refund", False),                                        # several providers send "" for no arguments
    ({"number": 7}, "delete_order", True),
    ('{"number": 7', "find_order", True),
    ("[7]", "find_order", True),
    ({}, "find_order", True),
    ({"number": "7"}, "find_order", True),
    ({"number": True}, "find_order", True),
    ({"number": 7, "channel": "phone"}, "find_order", True),
    ({"number": 7, "items": [{}]}, "find_order", True),
    ({"number": 7, "why": "x"}, "refund", True),                  # additionalProperties: false
])
def test_broken_call(args, name, broken):
    assert bool(toolcalls.flaw((call(args, name),), {"tools": TOOLS})) is broken


def test_schemas_we_can_not_read_are_not_held_against_the_model():
    odd = [{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "required": ["a"], "properties": {"a": {"anyOf": [{"type": "string"}, {"$ref": "#/x"}]},
                                                            "b": {"type": "thing"}, "c": True}}}},
           {"type": "function", "function": {"name": "g"}}]
    assert not toolcalls.flaw((call({"a": 1, "b": 2, "c": 3}, "f"), call({"z": 1}, "g")), {"tools": odd})


@pytest.mark.parametrize("extra,n,name,broken", [
    ({"tool_choice": "required"}, 0, "", True),
    ({"tool_choice": "required"}, 1, "refund", False),
    ({"tool_choice": {"type": "function", "function": {"name": "find_order"}}}, 1, "refund", True),
    ({"tool_choice": "none"}, 1, "refund", True),
    ({"tool_choice": "auto"}, 0, "", False),
    ({"parallel_tool_calls": False}, 2, "refund", True),
])
def test_the_apps_own_tool_settings_hold(extra, n, name, broken):
    calls = tuple(call({"number": 1}, name) for _ in range(n))
    assert bool(toolcalls.flaw(calls, {"tools": TOOLS, **extra})) is broken


@pytest.mark.parametrize("choice", [5, "", [], {}, {"function": None}, {"type": "function", "function": "x"},
                                    {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": []}}])
def test_a_tool_choice_we_can_not_read_is_not_held_against_the_model(choice):
    assert toolcalls.flaw((call({"number": 1}),), {"tools": TOOLS, "tool_choice": choice}) is None


def test_a_streamed_call_is_put_back_together():
    c = toolcalls.Collector()
    c.add([{"index": 0, "id": "a", "function": {"name": "find_order", "arguments": ""}}])
    c.add([{"index": 0, "function": {"arguments": '{"num'}}, {"index": 1, "id": "b", "function": {"name": "refund"}}])
    c.add([{"index": 0, "function": {"arguments": 'ber": 7}'}}, {"index": 1, "function": {"arguments": "{}"}}])
    assert c.calls == (toolcalls.Call("find_order", '{"number": 7}'), toolcalls.Call("refund", "{}"))
    whole = toolcalls.Collector()             # some providers send whole calls, without an index
    whole.add([{"id": "a", "function": {"name": "find_order", "arguments": "{}"}}])
    whole.add([{"id": "b", "function": {"name": "refund", "arguments": "{}"}}])
    whole.add(None)
    assert [x.name for x in whole.calls] == ["find_order", "refund"]
    twice = toolcalls.Collector()             # some number every call 0, and repeat the name with every piece
    for cid, name, args in (("a", "find_order", '{"number"'), ("a", "find_order", ": 7}"), ("b", "refund", "{}")):
        twice.add([{"index": 0, "id": cid, "function": {"name": name, "arguments": args}}])
    assert twice.calls == (toolcalls.Call("find_order", '{"number": 7}'), toolcalls.Call("refund", "{}"))


ODD = [None, 5, "x", {}, {"a": 1}, [None], [5], ["x"], [{}], [{"function": None}], [{"function": "f"}],
       [{"function": {"name": None, "arguments": None}}], [{"index": "0", "function": {"name": 5, "arguments": {"a": 1}}}]]


@pytest.mark.parametrize("odd", ODD)
def test_odd_shapes_never_raise(odd):
    """These run on every request and every answer: a surprise here would cost a user their answer."""
    c = toolcalls.Collector()
    c.add(odd)
    c.add(odd)
    assert all(isinstance(x.name, str) and isinstance(x.arguments, str) for x in c.calls + toolcalls.read({"tool_calls": odd}))
    b = {"tools": odd, "messages": [None, 5, {"role": "assistant", "tool_calls": odd}, {"role": "tool", "content": [None]}]}
    toolcalls.overhead(b), toolcalls.used(b), toolcalls.comparable(b), toolcalls.transcript(b["messages"])


@pytest.mark.anyio
@pytest.mark.parametrize("odd", ODD)
async def test_an_odd_answer_still_reaches_the_user(tmp_path, odd):
    msg = {"role": "assistant", "content": "ठीक है", "tool_calls": odd}
    app, _, _, _ = make(tmp_path, pol(tools={"exposure": 1.0, "check": 1.0}), {"candidate": msg})
    async with http(app) as c:
        r = await c.post("/v1/chat/completions", json=ask(1))
    await app.state.autopilot.drain()
    assert r.status_code == 200 and r.json()["choices"][0]["message"] == msg


# --- through the router --------------------------------------------------------------------------------------------

def says(text):
    return {"role": "assistant", "content": text}


def does(number, name="find_order", text=None):
    args = number if isinstance(number, str) else json.dumps({"number": number})
    return {"role": "assistant", "content": text, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": name, "arguments": args}}]}


class Agent(Provider):
    """Every model looks up the order, then answers in Hindi. The candidate can be told to do something else."""

    def __init__(self, cfg, vote="TIE", candidate=None, baseline=None, fail=None, status=None):
        super().__init__(cfg, vote=vote, fail=fail)
        self.acts, self.status = {"gpt": candidate, "qwen": baseline}, status or {}

    async def handle_async_request(self, request):
        body = json.loads(await request.aread())
        if not toolcalls.used(body):
            return await super().handle_async_request(request)
        self.seen.append(body)
        if body["model"] in self.status:
            return httpx.Response(self.status[body["model"]], json={"error": {"message": "no"}})
        last = body["messages"][-1]
        msg = self.acts.get(body["model"]) or (does(7) if last["role"] == "user" else says("आपका ऑर्डर कल आएगा।"))
        usage = {"prompt_tokens": 100, "completion_tokens": 10}
        if not body.get("stream"):
            return httpx.Response(200, json={"choices": [{"message": msg}], "usage": usage})
        deltas = [{"role": "assistant", "content": msg.get("content") or ""}]
        for i, c in enumerate(msg.get("tool_calls") or []):
            f = c["function"]
            deltas += [{"tool_calls": [{"index": i, "id": c["id"], "function": {"name": f["name"], "arguments": ""}}]}]
            deltas += [{"tool_calls": [{"index": i, "function": {"arguments": ch}}]} for ch in f["arguments"]]
        lines = [json.dumps({"choices": [{"index": 0, "delta": d}]}) for d in deltas]
        lines += [json.dumps({"choices": [], "usage": usage}), "[DONE]"]
        return httpx.Response(200, text="".join(f"data: {x}\n\n" for x in lines))


def pol(tools=None, plain=None):
    p = policy()
    p["languages"] = {k: {"model": "gpt", "exposure": 0.0, "check": 0.0, **e}
                      for k, e in ((WITH_TOOLS, tools), (HIN, plain)) if e is not None}
    return p


def make(tmp_path, p, provider=None, extra=None, **ap):
    cfg = config.from_dict({**cfg_dict(tmp_path, p, **ap), **(extra or {})})
    agent = Agent(cfg, **(provider or {}))
    store = Store(":memory:")
    return create_app(cfg, store=store, transport=agent), store, agent, cfg


def ask(i, **extra):
    return {"model": "yaptax-auto", "tools": TOOLS, "messages": [
        {"role": "system", "content": "Ask before you refund."}, {"role": "user", "content": HINDI.format(i)}], **extra}


def after_the_tool(i, **extra):
    b = ask(i, **extra)
    return {**b, "messages": [*b["messages"], does(7), {"role": "tool", "tool_call_id": "call_1",
                                                        "content": "order 7: arrives tomorrow"}]}


async def talk(app, n, steps=(ask,), **extra):
    """n chats of the given steps. The model that served each request, one list per chat."""
    out = []
    async with http(app) as c:
        for i in range(n):
            served = []
            for step in steps:
                r = await c.post("/v1/chat/completions", json=step(i, **extra))
                assert r.status_code == 200, r.text
                served.append(r.headers["x-yaptax-model"])
                await app.state.autopilot.drain()
            out.append(served)
    return out


def cells(store):
    return {(c["lang"], c["arm"], c["model"]): c for c in store.ap_export()["cells"]}


@pytest.mark.anyio
async def test_good_plain_answers_never_switch_chats_with_tools(tmp_path):
    app, store, _, _ = make(tmp_path, pol(plain={"exposure": 1.0}))
    assert await talk(app, 4, (ask, after_the_tool)) == [["qwen", "qwen"]] * 4
    c = cells(store)                                     # not switched, but counted: how much of the traffic is it?
    assert list(c) == [(WITH_TOOLS, "hold", "")] and (c[WITH_TOOLS, "hold", ""]["n"], c[WITH_TOOLS, "hold", ""]["requests"]) == (4, 8)


@pytest.mark.anyio
async def test_and_the_other_way_round(tmp_path):
    app, store, _, _ = make(tmp_path, pol(tools={"exposure": 1.0}))
    plain = lambda i: {k: v for k, v in ask(i).items() if k != "tools"}  # noqa: E731
    assert await talk(app, 3, (plain, ask)) == [["qwen", "gpt"]] * 3
    assert set(cells(store)) == {(HIN, "hold", ""), (WITH_TOOLS, "treat", "gpt")}


@pytest.mark.anyio
async def test_a_chat_keeps_its_model_from_the_call_to_the_answer(tmp_path):
    app, store, _, _ = make(tmp_path, pol(tools={"exposure": 0.5}))
    served = await talk(app, 60, (ask, after_the_tool))
    assert all(a == b for a, b in served) and 15 < sum(a == "gpt" for a, _ in served) < 45
    c = cells(store)
    assert sum(x["n"] for x in c.values()) == 60 and sum(x["requests"] for x in c.values()) == 120


@pytest.mark.anyio
@pytest.mark.parametrize("candidate,vote,good,judged_by_model", [
    (does(7), "no idea", True, False),                              # the same call: nothing to ask a judge
    (does('{ "number": 7.0 }'), "no idea", True, False),
    (does(8), "TIE", True, True),                                   # another number: the judge decides
    (does(8), "A", False, True),
    (says("आपका ऑर्डर नंबर क्या है?"), "TIE", True, True),              # asks back instead of calling
    (does(7, "delete_order"), "TIE", False, False),                 # no such tool
    (does('{"number": "seven"}'), "TIE", False, False),
    (does('{"numb'), "TIE", False, False),                          # cut off
    (says(""), "TIE", False, False),
    (says("Your order number, please?"), "TIE", False, False),      # Hindi question, English answer
    (does(7, text="Let me look that up for you."), "TIE", False, False),
    (does(7, text="आपका पैसा वापस कर दिया गया है।"), "A", False, True),   # the right call, but what does it tell the user?
    (does(7, text="आपका पैसा वापस कर दिया गया है।"), "TIE", True, True),
])
async def test_what_counts_as_a_good_step(tmp_path, candidate, vote, good, judged_by_model):
    app, store, agent, _ = make(tmp_path, pol(tools={"check": 1.0}), {"vote": vote, "candidate": candidate})
    await talk(app, 20)
    c = store.ap_export()["checks"][0]
    assert c["lang"] == WITH_TOOLS and c["judged"] > 0 and c["dropped"] == 0
    assert c["good"] == (c["judged"] if good else 0)
    assert any(b["model"] == "judge" for b in agent.seen) is judged_by_model


@pytest.mark.anyio
@pytest.mark.parametrize("both", [does(7, text="Let me look that up for you."), does(7, "old_name")])
async def test_not_worse_means_not_worse_than_the_baseline(tmp_path, both):
    """The app's own quirks (an English 'one moment', a tool missing from the list) are no fault of the new model."""
    app, store, _, _ = make(tmp_path, pol(tools={"check": 1.0}), {"candidate": both, "baseline": both})
    await talk(app, 12)
    c = store.ap_export()["checks"][0]
    assert c["judged"] > 0 and c["good"] == c["judged"]


@pytest.mark.anyio
async def test_the_other_model_gets_the_tools_and_the_judge_gets_the_whole_chat(tmp_path):
    app, _, agent, _ = make(tmp_path, pol(tools={"check": 1.0}), {"candidate": says("आपका ऑर्डर रद्द हो गया।")})
    await talk(app, 12, (after_the_tool,), tool_choice="auto", parallel_tool_calls=False)
    tried = next(b for b in agent.seen if b["model"] == "gpt")
    assert tried["tools"] == TOOLS and tried["tool_choice"] == "auto" and tried["parallel_tool_calls"] is False
    asked = next(b for b in agent.seen if b["model"] == "judge")
    text = asked["messages"][0]["content"]
    for part in ("Ask before you refund.", "ऑर्डर कहाँ है", 'find_order({"number": 7})', "arrives tomorrow",
                 "Pay the money back", "रद्द", "कल आएगा"):
        assert part in text
    assert "tools" not in asked


@pytest.mark.anyio
async def test_later_steps_are_checked_too_and_a_chat_only_once(tmp_path):
    app, store, agent, _ = make(tmp_path, pol(tools={"check": 1.0}))
    await talk(app, 60, (ask, after_the_tool))
    steps = [b["messages"][-1]["role"] for b in agent.seen if b["model"] == "gpt"]
    assert steps.count("user") > 10 and steps.count("tool") > 5
    assert store.ap_export()["checks"][0]["judged"] == len(steps) <= 60


@pytest.mark.anyio
async def test_bad_calls_stop_only_the_chats_with_tools(tmp_path):
    p = pol(tools={"exposure": 1.0, "check": 1.0, "stop": [[4, 1]]}, plain={"exposure": 1.0})
    app, store, _, _ = make(tmp_path, p, {"candidate": does(7, "delete_order")})
    served = [s for s, in await talk(app, 40)]
    assert served[0] == "gpt" and served[-1] == "qwen"
    assert [h["lang"] for h in store.ap_export()["halts"]] == [WITH_TOOLS]
    plain = lambda i: {k: v for k, v in ask(i).items() if k != "tools"}  # noqa: E731
    assert await talk(app, 2, (plain,)) == [["gpt"], ["gpt"]]


@pytest.mark.anyio
@pytest.mark.parametrize("candidate,good", [(does(7), True), (does(7, "delete_order"), False)])
async def test_streamed_calls_are_read_and_compared(tmp_path, candidate, good):
    app, store, _, _ = make(tmp_path, pol(tools={"exposure": 1.0, "check": 1.0}), {"candidate": candidate})
    async with http(app) as c:
        for i in range(12):
            r = await c.post("/v1/chat/completions", json=ask(i, stream=True))
            assert "find_order" in r.text or "delete_order" in r.text
            await app.state.autopilot.drain()
    k = store.ap_export()["checks"][0]
    assert k["judged"] > 0 and k["good"] == (k["judged"] if good else 0)


@pytest.mark.anyio
@pytest.mark.parametrize("extra", [
    {"response_format": {"type": "json_object"}},
    {"functions": [{"name": "f"}]},
    {"tools": [{"type": "custom", "custom": {"name": "sql"}}]},
    {"tools": [{"type": "web_search"}]},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]}]},
])
async def test_what_we_can_not_compare_stays_on_the_baseline_and_out_of_the_numbers(tmp_path, extra):
    app, store, _, _ = make(tmp_path, pol(tools={"exposure": 1.0}, plain={"exposure": 1.0}))
    async with http(app) as c:
        r = await c.post("/v1/chat/completions", json={**ask(1), **extra}, headers={"x-yaptax-lang": "hi"})
    assert r.headers["x-yaptax-model"] == "qwen" and store.ap_export()["cells"] == []


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", [400, 401, 422])
async def test_a_model_autopilot_picked_can_never_cost_the_user_an_answer(tmp_path, status, stream):
    """The baseline can serve this request. That the other model refuses its format is not the user's problem."""
    app, _, _, _ = make(tmp_path, pol(tools={"exposure": 1.0}), {"status": {"gpt": status}})
    assert await talk(app, 2, (after_the_tool,), stream=stream) == [["qwen"], ["qwen"]]


@pytest.mark.anyio
async def test_a_model_you_pinned_still_shows_its_own_error(tmp_path):
    app, _, agent, _ = make(tmp_path, pol(tools={"exposure": 1.0}), {"status": {"gpt": 400}})
    async with http(app) as c:
        r = await c.post("/v1/chat/completions", json={**ask(1), "model": "gpt"})
    assert r.status_code == 400 and len(agent.seen) == 1


@pytest.mark.anyio
async def test_nothing_from_the_chat_is_stored(tmp_path):
    app, store, _, cfg = make(tmp_path, pol(tools={"exposure": 0.5, "check": 1.0}), {"candidate": does(987654)})
    await talk(app, 10, (ask, after_the_tool))
    dump = "\n".join(store._db.iterdump()) + json.dumps(autopilot.export(cfg, store))
    assert "987654" not in dump and "find_order" not in dump and "ऑर्डर" not in dump and "tomorrow" not in dump
    assert autopilot.export(cfg, store)["allowed"][WITH_TOOLS] == ["qwen", "gpt", "judge"]


# --- Claude ----------------------------------------------------------------------------------------------------------

class ClaudeWithTools:
    def __init__(self):
        self.messages, self.params = self, []

    async def create(self, **params):
        self.params.append(params)
        return {"id": "m", "content": [{"type": "tool_use", "id": "t1", "name": "find_order", "input": {"number": 7}}],
                "stop_reason": "tool_use", "usage": {"input_tokens": 50, "output_tokens": 9}}

    def stream(self, **params):
        self.params.append(params)
        ns = SimpleNamespace

        class S:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def __aiter__(self):
                yield ns(type="content_block_start", index=1, content_block=ns(type="tool_use", id="t1", name="find_order"))
                for part in ('{"numb', 'er": 7}'):
                    yield ns(type="content_block_delta", index=1, delta=ns(type="input_json_delta", partial_json=part))

            async def get_final_message(self):
                return ns(stop_reason="tool_use", usage={"input_tokens": 50, "output_tokens": 9})
        return S()


@pytest.mark.anyio
@pytest.mark.parametrize("exposure,stream", [(0.0, False), (1.0, False), (1.0, True)])
async def test_claude_as_the_model_being_tried(tmp_path, exposure, stream):
    d = cfg_dict(tmp_path, pol(tools={"exposure": exposure, "check": 1.0}))
    d["models"][1] = {**d["models"][1], "provider": "anthropic"}
    cfg, claude, store = config.from_dict(d), ClaudeWithTools(), Store(":memory:")
    app = create_app(cfg, store=store, transport=Agent(cfg), anthropic_clients={"gpt": claude})
    await talk(app, 12, stream=stream)
    c = store.ap_export()["checks"][0]
    assert c["judged"] == c["good"] > 0 and claude.params[0]["tools"][0]["name"] == "find_order"


@pytest.mark.anyio
@pytest.mark.parametrize("picked_by,served", [("autopilot", "qwen"), ("you", "gpt")])
async def test_claude_refusing_a_stream_is_not_the_users_problem(tmp_path, picked_by, served):
    class Refuses(ClaudeWithTools):
        def stream(self, **params):
            class S:
                async def __aenter__(self):
                    e = RuntimeError("tools: not supported")
                    e.status_code = 400
                    raise e

                async def __aexit__(self, *a):
                    return False
            return S()

    d = cfg_dict(tmp_path, pol(tools={"exposure": 1.0}))
    d["models"][1] = {**d["models"][1], "provider": "anthropic"}
    cfg, store = config.from_dict(d), Store(":memory:")
    app = create_app(cfg, store=store, transport=Agent(cfg), anthropic_clients={"gpt": Refuses()})
    async with http(app) as c:
        r = await c.post("/v1/chat/completions",
                         json={**ask(1, stream=True), "model": "yaptax-auto" if picked_by == "autopilot" else "gpt"})
    assert r.headers["x-yaptax-model"] == served and "[DONE]" in r.text
    assert ("not supported" in r.text) is (picked_by == "you") and ("find_order" in r.text) is (picked_by == "autopilot")
    assert [x["status"] for x in store._rows("SELECT status FROM requests")] == ([400, 200] if picked_by == "autopilot" else [502])


def test_one_call_at_a_time_reaches_claude():
    p = anthropic_adapter.to_anthropic(ask(1, parallel_tool_calls=False), "claude")
    assert p["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    p = anthropic_adapter.to_anthropic(ask(1, parallel_tool_calls=False, tool_choice="required"), "claude")
    assert p["tool_choice"] == {"type": "any", "disable_parallel_tool_use": True}
    assert "tool_choice" not in anthropic_adapter.to_anthropic(ask(1), "claude")
    p = anthropic_adapter.to_anthropic(ask(1, parallel_tool_calls=False, tool_choice="none"), "claude")
    assert p["tool_choice"] == {"type": "none"}


# --- money -----------------------------------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_tool_definitions_count_on_both_sides_of_the_dashboard(tmp_path):
    """They are part of what the baseline would have cost. Without them, a cheaper model looks like a loss."""
    big = [{"type": "function", "function": {"name": f"tool_{i}", "description": "Look up something useful. " * 20,
                                             "parameters": {"type": "object", "properties": {}}}} for i in range(20)]
    cfg = config.from_dict(cfg_dict(tmp_path, pol()))
    with_tools = engine.decide(cfg, ask(1)["messages"], "hi", *toolcalls.overhead({**ask(1), "tools": big}))
    without = engine.decide(cfg, ask(1)["messages"], "hi")
    assert with_tools.baseline.input_tokens > without.baseline.input_tokens + 1500
    tools, calls = toolcalls.overhead({"messages": after_the_tool(1)["messages"]})
    assert tools == "" and "find_order" in calls and "arrives" not in calls    # results are counted with the messages
    longer = engine.decide(cfg, ask(1)["messages"], "hi", "", calls * 50)
    assert longer.baseline.input_tokens > without.baseline.input_tokens + 200


def test_the_same_tool_list_is_counted_once(tmp_path):
    """An app sends the same tools with every request, and a long list takes longer to count than all the rest."""
    cfg = config.from_dict(cfg_dict(tmp_path, pol()))
    engine._tool_tokens.cache_clear()
    for i in range(10):
        engine.decide(cfg, ask(i)["messages"], "hi", *toolcalls.overhead(ask(i)))
    seen = engine._tool_tokens.cache_info()
    assert seen.misses == len(cfg.models) and seen.hits >= 9 * seen.misses


@pytest.mark.anyio
async def test_calls_are_counted_when_the_provider_reports_no_usage(tmp_path):
    class NoUsage(Agent):
        async def handle_async_request(self, request):
            r = await super().handle_async_request(request)
            d = json.loads(await r.aread())
            return httpx.Response(200, json={k: v for k, v in d.items() if k != "usage"})

    cfg, store = config.from_dict(cfg_dict(tmp_path, pol())), Store(":memory:")
    app = create_app(cfg, store=store, transport=NoUsage(cfg))
    await talk(app, 1)
    assert store._rows("SELECT completion_tokens c FROM requests")[0]["c"] >= 5


# --- policy, command line, receipt, demo --------------------------------------------------------------------------------

def test_policy_keys_with_tools_follow_the_languages_rules(tmp_path):
    cfg = config.from_dict({**cfg_dict(tmp_path, pol()), "languages": {HIN: {"deny": ["gpt"]}}})
    p = autopilot.parse_policy({"schema": 1, "languages": {
        WITH_TOOLS: {"model": "gpt"}, "tam_Taml+tools": {"model": "gpt"}, "tam_Taml+images": {"model": "gpt"}}}, cfg)
    assert list(p.languages) == ["tam_Taml+tools"] and len(p.notes) == 2


def test_chats_with_tools_stop_sooner_but_not_by_accident():
    """One bad step spoils a chat of several, so a model has to be right more often per step."""
    def stopped(right, table):
        entry, alive, out = autopilot.Entry("m", stop=table), {0: 1.0}, 0.0
        for n in range(1, 41):
            after = {}
            for k, p in alive.items():
                after[k + 1] = after.get(k + 1, 0) + p * right
                after[k] = after.get(k, 0) + p * (1 - right)
            out += sum(p for k, p in after.items() if entry.stopped_by(n, k))
            alive = {k: p for k, p in after.items() if not entry.stopped_by(n, k)}
        return out

    assert stopped(0.95, autopilot.STOP_TOOLS) < 0.02
    assert stopped(0.8, autopilot.STOP_TOOLS) > 0.7 > 0.4 > stopped(0.8, autopilot.STOP)


def test_cli_init_for_tools_keeps_what_is_there(tmp_path, capsys):
    toml, out = tmp_path / "router.toml", tmp_path / "policy.json"
    toml.write_text('baseline = "qwen"\n' + "".join(
        f'[[models]]\nname = "{n}"\nbase_url = "http://x/v1"\ninput_per_million = 1\noutput_per_million = 2\n'
        for n in ("qwen", "gpt")), encoding="utf-8")
    base = ["autopilot", "init", "--config", str(toml), "--lang", "hi", "--model", "gpt", "--out", str(out)]
    assert main(base) == 0
    assert main([*base, "--tools", "--add", "--exposure", "0.2"]) == 0
    langs = autopilot.load_policy(out, config.load(toml)).languages
    assert langs[HIN].exposure == 0 and langs[WITH_TOOLS].exposure == 0.2
    assert langs[HIN].stop == autopilot.STOP and langs[WITH_TOOLS].stop == autopilot.STOP_TOOLS
    capsys.readouterr()
    assert main([*base, "--tools"]) == 0                              # without --add: a fresh policy, as before
    assert "no longer has hin_Deva" in capsys.readouterr().err        # but it says what that took away
    assert list(autopilot.load_policy(out, config.load(toml)).languages) == [WITH_TOOLS]
    out.write_text("{broken", encoding="utf-8")
    assert main([*base, "--add"]) == 2 and out.read_text(encoding="utf-8") == "{broken"
    assert main(["autopilot", "init", "--config", str(toml), "--tools"]) == 2


def test_adding_an_entry_does_not_bring_back_a_model_that_was_stopped(tmp_path):
    p = pol(plain={"exposure": 1.0})
    p["based_on"] = 1000.0
    cfg = config.from_dict(cfg_dict(tmp_path, p))
    store = Store(":memory:")
    store.ap_halt(HIN, "gpt")
    f = tmp_path / "policy.json"
    langs = autopilot.kept(f, cfg)
    assert langs[HIN]["based_on"] == 1000.0
    f.write_text(json.dumps({"schema": 1, "languages": {**langs, WITH_TOOLS: {"model": "gpt"}}}), encoding="utf-8")
    a = autopilot.Autopilot(cfg, store)
    assert a._stopped(HIN, a.policy.languages[HIN])
    store.ap_halt(WITH_TOOLS, "gpt")
    assert a.policy.languages[WITH_TOOLS].based_on is None


def test_the_receipt_names_chats_with_tools():
    from test_autopilot import world

    w = world()
    w["cells"] = [{**c, "lang": WITH_TOOLS} for c in w["cells"]]
    assert "| Hindi, with tools | gpt |" in proof.receipt(w)
    assert proof.label("xyz_Abcd") == "xyz_Abcd" and proof.label("eng_Latn") == "English"


def test_the_demo_with_tools(capsys):
    from yaptax.router import autopilot_demo

    lines = []
    counts = autopilot_demo.run(out=lines.append, tools=True)
    assert [(h["lang"], h["model"]) for h in counts["halts"]] == [("tam_Taml+tools", "cheap-b")]
    assert any("order number" in x for x in lines)
    assert not any(c["arm"] == "treat" for c in counts["cells"] if c["lang"].startswith("tam_Taml"))
    p = proof.prove(counts, lang=WITH_TOOLS)
    assert 0 < p.proven < p.saving
    assert main(["autopilot", "demo", "--tools"]) == 0 and "Hindi, with tools" in capsys.readouterr().out
