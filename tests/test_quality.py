"""Tests for `yaptax quality`. A fake HTTP transport plays every model, so nothing touches the network."""

import json

import httpx
import pytest

pytest.importorskip("fastapi")  # the router extra; quality lives next to it

from yaptax import cli
from yaptax.router import config, quality

HINDI = ["मेरा ऑर्डर कहाँ है?", "मुझे पैसे वापस चाहिए।", "डिलीवरी कब होगी?"]


def cfg(judge_in_allow: bool = False) -> config.Config:
    models = [
        ("big", 10.0), ("cheap", 1.0), ("lazy", 1.0), ("dear", 100.0), ("worse", 1.0), ("judge", 5.0),
    ]
    allow = ["big", "cheap", "lazy", "dear", "worse"] + (["judge"] if judge_in_allow else [])
    return config.from_dict({
        "baseline": "big",
        "models": [{"name": n, "base_url": "http://fake/v1", "tokenizer": "o200k",
                    "input_per_million": p, "output_per_million": p} for n, p in models],
        "languages": {"hin_Deva": {"allow": allow}},
    })


class Fake:
    """Answers per model: big and cheap answer in Hindi, lazy in English, worse adds a WORSE marker,
    dear answers fine but costs more. The judge prefers any answer without WORSE and calls the rest a tie."""

    def __init__(self, biased_judge: bool = False):
        self.calls: dict[str, int] = {}
        self.biased = biased_judge

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model = body["model"]
        self.calls[model] = self.calls.get(model, 0) + 1
        user = body["messages"][-1]["content"]
        if model == "judge" and "Answer A:" in user:
            if self.biased:
                vote = "A"
            else:
                a = user.split("Answer A:")[1].split("Answer B:")[0]
                b = user.split("Answer B:")[1]
                vote = "B" if "WORSE" in a and "WORSE" not in b else "A" if "WORSE" in b and "WORSE" not in a else "TIE"
            text = vote
        elif model == "lazy":
            text = "Your order is on the way and will reach you soon."
        elif model == "worse":
            text = user + " WORSE"
        else:
            text = "जवाब: " + user
        usage = {"prompt_tokens": 20, "completion_tokens": 30}
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text}}],
                                         "usage": usage})


def run(fake: Fake, judge: str | None = "judge", c: config.Config | None = None):
    client = quality.Client(transport=httpx.MockTransport(fake))
    try:
        return quality.run(c or cfg(), {"hin_Deva": HINDI}, judge=judge, client=client, workers=2)
    finally:
        client.close()


def test_language_check():
    ok = quality.language_ok
    assert ok("hin_Deva", "आपका ऑर्डर रास्ते में है") is True
    assert ok("hin_Deva", "Your order is on the way") is False
    assert ok("spa_Latn", "Your order is on the way and it will arrive") is False
    assert ok("spa_Latn", "Su pedido llega mañana") is True
    assert ok("eng_Latn", "Your order is on the way") is True
    assert ok("tam_Taml", "आपका ऑर्डर") is False      # Devanagari reply to a Tamil question
    assert ok("unknown", "anything") is None


def test_wilson_interval():
    lo, hi = quality.wilson(18, 20)
    assert 0.65 < lo < 0.75 and 0.95 < hi < 0.99
    assert quality.wilson(0, 0) == (0.0, 1.0)


def test_verdicts_with_judge():
    fake = Fake()
    rows = {r.model: r for r in run(fake)}
    v = lambda m: quality.verdict(rows[m], 0.9, True)
    assert v("cheap") == "pass"
    assert v("lazy") == "fail: wrong language"
    assert v("worse") == "fail: worse answers"
    assert v("dear") == "not cheaper"
    assert rows["dear"].judged == 0                  # no judge money spent on a dearer model
    assert rows["cheap"].judged == 3 and rows["cheap"].not_worse == 3
    assert rows["cheap"].cost < rows["cheap"].baseline_cost


def test_rules_allow_only_passing_models():
    c = cfg()
    rows = run(Fake(), c=c)
    toml = quality.rules_toml(c, rows, 0.9, True)
    assert "[languages.hin_Deva]" in toml
    assert 'allow = ["big", "cheap"]' in toml
    config.from_dict({"models": [{"name": n, "base_url": "http://x/v1", "input_per_million": 1,
                                  "output_per_million": 1} for n in ("big", "cheap")],
                      "languages": {"hin_Deva": {"allow": ["big", "cheap"]}}})  # the rule loads in a config


def test_position_biased_judge_is_inconsistent():
    rows = {r.model: r for r in run(Fake(biased_judge=True))}
    assert rows["cheap"].not_worse == 0
    assert all(p.verdict == "inconsistent" for p in rows["cheap"].pairs)
    assert quality.verdict(rows["cheap"], 0.9, True) == "fail: worse answers"


def test_without_judge_rows_are_unjudged_and_rules_say_review():
    c = cfg()
    rows = {r.model: r for r in run(Fake(), judge=None, c=c)}
    assert quality.verdict(rows["cheap"], 0.9, False) == "unjudged"
    toml = quality.rules_toml(c, list(rows.values()), 0.9, False)
    assert "unjudged, review before adding: cheap, worse" in toml
    assert 'allow = ["big"]' in toml


def test_errors_count_as_missing_answers():
    def handler(request):
        body = json.loads(request.content)
        if body["model"] == "cheap":
            return httpx.Response(503, json={"error": {"message": "down"}})
        return Fake()(request)
    client = quality.Client(transport=httpx.MockTransport(handler))
    rows = {r.model: r for r in quality.run(cfg(), {"hin_Deva": HINDI}, judge=None, client=client)}
    client.close()
    assert rows["cheap"].answered == 0
    assert quality.verdict(rows["cheap"], 0.9, False) == "fail: missing answers"
    assert rows["cheap"].pairs[0].candidate.error.startswith("HTTP 503")


def test_render_and_pairs():
    c = cfg(judge_in_allow=True)
    rows = run(Fake(), c=c)
    md = quality.render(c, rows, "judge", 0.9, 20)
    assert md.startswith("# Answer quality check")
    assert "| Hindi (hin_Deva) | `cheap` | 3/3 |" in md and "**pass**" in md
    assert "also one of the models being compared" in md
    lines = quality.pairs_jsonl(rows).strip().splitlines()
    assert len(lines) == 3 * 5 and json.loads(lines[0])["lang"] == "hin_Deva"


def test_group_prompts_uses_labels_and_samples():
    recs = [("hola", "es")] * 30 + [("मेरा ऑर्डर", None)] * 3 + [("x", "nonsense-label")]
    g = quality.group_prompts(recs, per_language=5)
    assert len(g["spa_Latn"]) == 5 and len(g["hin_Deva"]) == 3


def test_cli_needs_config_or_demo(capsys):
    assert cli.main(["quality"]) == 2
    assert "--config" in capsys.readouterr().err


def test_reasoning_model_out_of_tokens_is_explained():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "",
                                                                  "reasoning": "Thinking..."},
                                                      "finish_reason": "length"}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 600}})
    client = quality.Client(transport=httpx.MockTransport(handler))
    r = client.chat(cfg().models["cheap"], [{"role": "user", "content": "hi"}])
    client.close()
    assert not r.ok and "thinking" in r.error and "--max-tokens" in r.error


def test_parse_vote_variants():
    p = quality._parse_vote
    assert p("B") == "B" and p("**A**") == "A" and p("Answer: B") == "B" and p("tie") == "TIE"
    assert p("I think a fair call is TIE") == "TIE"
    assert p("no idea") is None
