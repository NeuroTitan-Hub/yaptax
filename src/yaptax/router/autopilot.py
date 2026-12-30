"""Autopilot: switch a language to a cheaper model only when it is shown to be as good, and prove the saving.

The router reads a small policy file. For each language it names one model to work on, and:

    exposure  the share of conversations sent to that model. The rest stay on the baseline as a control group.
    check     the chance that a request's answer is also produced by the other model and compared by a judge, at
              most once per conversation. This happens after the user has their answer, so nobody waits for it.
    stop      a table of [checks, good answers]: at that many checks with that few good answers, the language
              goes back to the baseline at once, without waiting for a new policy. Left out, it is the standard
              table below. An empty table switches the stop off.

You can write the policy by hand (`yaptax autopilot init`), or have it planned for you.

What a policy can not do: it can only name models that are in your own config and allowed for that language. It
holds no addresses and no keys, and it can not pick the judge. So a policy can never send your prompts anywhere
you have not already set up yourself. Your `deny` rules hold for the control group and for the judge too.

A checked request is sent to both models and to the judge, so checks cost money. `max_check_share` caps that.

Chats with tools are a group of their own, with their own entry in the policy ("hin_Deva+tools"), their own split, checks
and stop: good plain answers say nothing about calling tools well. Without such an entry they stay on the baseline.
How two steps are compared is in toolcalls.py. A chat is checked at one of its steps, picked by chance.

Requests with images or a required output format stay on the baseline: nothing here can compare those.

What is stored: counts, costs and verdicts. Conversations are kept apart by a salted hash that never leaves
this machine. No prompt or answer text is written anywhere.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path

from ..proof import WITH_TOOLS
from . import anthropic_adapter, engine, quality, toolcalls
from .config import Config, Model
from .store import Store

RELOAD_SECONDS = 5.0
MAX_PARALLEL_CHECKS = 4
EMPTY = "empty answer"
JUDGE_TOKENS = 2048      # room for a judge that thinks first, and a limit on what one vote can cost
# Stop at that many checks with at most that many good answers. A chat with tools has several steps and one bad one
# spoils it, so there a model has to be right more often: one that is right in 80% of its steps is stopped within 40
# checks 7 times out of 10, one that is right in 95% about once in 100.
STOP = ((5, 1), (10, 5), (20, 13), (40, 30))
STOP_TOOLS = ((5, 2), (10, 6), (20, 15), (40, 33))
MAX_STEP_CHECK = 0.5     # a chat with tools is checked once: leave a chance for the steps after the first


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class Entry:
    model: str
    exposure: float = 0.0
    check: float = 0.0
    stop: tuple[tuple[int, int], ...] = ()
    round: int = 0       # raise it to try a stopped model again with a clean count
    based_on: float | None = None  # like the policy's, for this entry alone

    def epoch(self, baseline: str) -> str:
        """Changes whenever the comparison changes, so counts from different splits are never mixed."""
        return hashlib.sha256(f"{baseline}|{self.model}|{self.exposure:.6f}|{self.round}".encode()).hexdigest()[:10]

    def stopped_by(self, checks: int, good: int) -> bool:
        return any(checks >= n and good <= most for n, most in self.stop)


@dataclass(frozen=True)
class Policy:
    id: str
    languages: dict[str, Entry]
    expires: float | None = None
    based_on: float = 0.0           # the newest event the author had seen; later stops overrule this policy
    notes: tuple[str, ...] = ()     # entries that were ignored, and why

    def entry(self, lang: str, now: float | None = None) -> Entry | None:
        if self.expires is not None and (now or time.time()) > self.expires:
            return None             # nobody is watching any more: back to the baseline
        return self.languages.get(lang)


def _share(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
        raise PolicyError(f"{what} must be a number from 0 to 1, not {v!r}")
    return float(v)


def parse_policy(d: dict, cfg: Config, written: float = 0.0) -> Policy:
    """Check a policy against the config. Bad values are an error; models you have not allowed are ignored."""
    if not isinstance(d, dict) or d.get("schema") != 1:
        raise PolicyError("not a yaptax policy (expected \"schema\": 1)")
    langs: dict[str, Entry] = {}
    notes = []
    if d.get("baseline") not in (None, cfg.baseline):
        raise PolicyError(f"this policy was made for baseline {d['baseline']!r}, but the config says {cfg.baseline!r}")
    for code, e in (d.get("languages") or {}).items():
        name = e.get("model")
        lang = code.removesuffix(WITH_TOOLS)
        if "+" in lang:
            notes.append(f"{code}: this yaptax does not know this kind of chat, ignored")
            continue
        if name not in cfg.models:
            notes.append(f"{code}: {name!r} is not in your config, ignored")
            continue
        if name == cfg.baseline:
            continue
        if name not in {m.name for m in cfg.allowed(lang)}:
            notes.append(f"{code}: your config does not allow {name!r} here, ignored")
            continue
        stop = tuple((int(n), int(k)) for n, k in e.get("stop", STOP if lang == code else STOP_TOOLS))
        langs[code] = Entry(name, _share(e.get("exposure", 0), f"{code}.exposure"),
                            _share(e.get("check", 0), f"{code}.check"), stop, int(e.get("round", 0)),
                            float(e["based_on"]) if e.get("based_on") is not None else None)
    expires = d.get("expires")
    return Policy(str(d.get("id", "local")), langs, float(expires) if expires is not None else None,
                  float(d.get("based_on") or written), tuple(notes))


def load_policy(path: str | Path, cfg: Config) -> Policy:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as e:
        raise PolicyError(f"{path}: not valid JSON ({e})") from None
    return parse_policy(d, cfg, Path(path).stat().st_mtime)


def kept(path: str | Path, cfg: Config) -> dict:
    """The entries of a policy file, to write a new file with one more. Each keeps its own date: adding a language is
    no reason to try a stopped model again in another."""
    policy = load_policy(path, cfg)
    entries = json.loads(Path(path).read_text(encoding="utf-8")).get("languages") or {}
    return {k: {"based_on": policy.based_on, **e} for k, e in entries.items()}


@dataclass(frozen=True)
class Assignment:
    unit: str            # salted hash of the conversation, local only
    lang: str            # the language, plus "+tools" for a chat with tools
    epoch: str
    arm: str             # "treat" or "hold"
    model: str           # the model being tried ("" when this language is only being observed)
    expected: float      # what the first request should cost on the baseline, known before routing
    check: float


def in_scope(body: dict) -> bool:
    """Text and ordinary tool calls: what the checks can compare."""
    if not toolcalls.comparable(body) or body.get("n", 1) not in (None, 1):
        return False
    if (body.get("response_format") or {}).get("type", "text") != "text":
        return False
    for m in body.get("messages") or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list) and any(not isinstance(p, dict) or p.get("type") != "text" for p in c):
            return False
    return True


class Autopilot:
    def __init__(self, cfg: Config, store: Store, call=None):
        self.cfg, self.store = cfg, store
        self.path = Path(cfg.policy) if cfg.policy else None
        self.policy: Policy | None = None
        self.error: str | None = None
        self._mtime: float | None = None
        self._looked = 0.0
        self._salt = store.ap_salt()
        self._chance = random.random            # the demo puts its own dice here, so that every run is the same
        self._halted = store.ap_halts()
        self._call = call                       # async (Model, messages, body) -> quality.Reply
        self._tasks: set[asyncio.Task] = set()
        self.refresh(force=True)

    # --- policy ---------------------------------------------------------------------------------------------

    @property
    def on(self) -> bool:
        return self.path is not None

    def refresh(self, force: bool = False) -> None:
        """Pick up a changed policy file without a restart. A broken file never replaces a working policy."""
        now = time.monotonic()
        if self.path is None or (not force and now - self._looked < RELOAD_SECONDS):
            return
        self._looked = now
        try:
            mtime = self.path.stat().st_mtime
            if mtime == self._mtime:
                return
            self.policy, self.error, self._mtime = load_policy(self.path, self.cfg), None, mtime
        except (OSError, PolicyError, TypeError, ValueError, KeyError, AttributeError) as e:
            self.error = str(e)

    # --- routing --------------------------------------------------------------------------------------------

    def _unit(self, body: dict, conversation: str | None, kind: str) -> str:
        if conversation:
            key = "id|" + conversation
        else:
            msgs = [m for m in body.get("messages") or [] if isinstance(m, dict)]
            first = next((m for m in msgs if m.get("role") == "user"), {})
            system = [m for m in msgs if m.get("role") in ("system", "developer")]
            key = "|".join([time.strftime("%Y-%m-%d", time.gmtime()), str(body.get("user") or ""),
                            engine.message_text(system), engine.message_text([first])])
        return hashlib.sha256((self._salt + kind + key).encode("utf-8", "surrogatepass")).hexdigest()[:24]

    def assign(self, body: dict, d: engine.Decision, conversation: str | None = None
               ) -> tuple[engine.Decision, Assignment | None]:
        """The model for this request. A conversation keeps its group, so nobody switches model mid-chat."""
        self.refresh()
        ok = {m.name for m in self.cfg.allowed(d.lang)}
        if self.cfg.baseline not in ok:
            return d, None          # your rules keep the baseline out of this language, so there is no control group
        base = replace(d, chosen=self.cfg.models[self.cfg.baseline])
        if not in_scope(body):
            return base, None
        kind = WITH_TOOLS if toolcalls.used(body) else ""
        unit = self._unit(body, conversation, kind)
        lang = self.store.ap_lang(unit) or d.lang + kind
        entry = self.policy.entry(lang) if self.policy else None
        if entry is None or self._stopped(lang, entry):
            return base, Assignment(unit, lang, "observe", "hold", "", d.baseline.est_cost, 0.0)
        treat = int(unit[:12], 16) / 16 ** 12 < entry.exposure
        usable = entry.model in ok  # a chat can change language: your rules for the new one still hold
        check = entry.check if usable and not self.cfg.denied(d.lang, self.cfg.judge or "") else 0.0
        if kind:
            check = min(check, MAX_STEP_CHECK)
        a = Assignment(unit, lang, entry.epoch(self.cfg.baseline), "treat" if treat else "hold", entry.model,
                       d.baseline.est_cost, check)
        return (replace(d, chosen=self.cfg.models[entry.model]) if treat and usable else base), a

    def _stopped(self, lang: str, entry: Entry) -> bool:
        seen = self.policy.based_on if entry.based_on is None else entry.based_on
        return self._halted.get((lang, entry.model), 0.0) > seen

    def record(self, a: Assignment, d: engine.Decision, cost: float) -> None:
        self.store.ap_add(a, cost, {c.model: c.est_cost for c in d.candidates})

    # --- checking answers, after the user has theirs ---------------------------------------------------------

    def after(self, a: Assignment | None, body: dict, served: str, shown: quality.Reply | None, cost: float) -> None:
        """Maybe compare this answer with the other model's, in the background. `shown` is None when the user left
        before the answer was complete: half an answer can not be compared."""
        if a is None or shown is None or not a.model or not self.cfg.judge or self._chance() >= a.check:
            return
        if (len(self._tasks) >= MAX_PARALLEL_CHECKS or not self.store.ap_can_afford(self.cfg.max_check_share)
                or not self.store.ap_claim_check(a)):
            return
        t = asyncio.create_task(self._check(a, body, served, shown, cost))
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def _check(self, a: Assignment, body: dict, served: str, shown: quality.Reply, cost: float) -> None:
        base, cand = self.cfg.models[self.cfg.baseline], self.cfg.models[a.model]
        other = base if served == cand.name else cand
        r = await self._call(other, body["messages"], body)
        spent = engine.cost(other, r.prompt_tokens, r.completion_tokens)
        if r.error and not (r.error == EMPTY and other is cand):
            self.store.ap_check(a, None, 0.0, 0.0, spent)   # an outage says nothing about how good the answers are
            return
        if served == cand.name:
            new, old, cand_cost, base_cost = shown, r, cost, spent
        else:
            new, old, cand_cost, base_cost = r, shown, spent, cost
        good = settled(a.lang.removesuffix(WITH_TOOLS), body, old, new)
        if good is None:
            good, judge_cost = await self._judge(body, old, new)
            spent += judge_cost
        self.store.ap_check(a, good, base_cost, cand_cost, spent)
        entry = self.policy.entry(a.lang) if self.policy else None
        if good is False and entry and entry.model == a.model:
            n, k = self.store.ap_tally(a.lang, a.model, a.epoch)
            if entry.stopped_by(n, k):
                self.store.ap_halt(a.lang, a.model)
                self._halted = self.store.ap_halts()

    async def _judge(self, body: dict, base: quality.Reply, cand: quality.Reply) -> tuple[bool | None, float]:
        """(good?, cost). Asked twice with the answers swapped. Good means not worse both times. None when the
        judge failed to vote: a broken judge is not evidence about the answer."""
        def question(a: quality.Reply, b: quality.Reply) -> str:
            if toolcalls.used(body):
                return toolcalls.question(body, (a.text, a.calls), (b.text, b.calls))
            return quality.JUDGE_PROMPT.format(question=engine.user_text(body["messages"]), a=a.text, b=b.text)

        jm = self.cfg.models[self.cfg.judge]
        votes, spent = [], 0.0
        for x, y in ((base, cand), (cand, base)):
            r = await self._call(jm, [{"role": "user", "content": question(x, y)}], {"max_tokens": JUDGE_TOKENS})
            spent += engine.cost(jm, r.prompt_tokens, r.completion_tokens)
            votes.append(quality._parse_vote(r.text) if r.ok else None)
        if None in votes:
            return None, spent
        return votes[0] in ("B", "TIE") and votes[1] in ("A", "TIE"), spent


def settled(lang: str, body: dict, base: quality.Reply, cand: quality.Reply) -> bool | None:
    """Is the candidate's answer good (True) or bad (False), or does a judge have to say (None)?"""
    if not cand.text.strip() and not cand.calls:
        return False                                        # no answer
    foreign = quality.language_ok(lang, cand.text) is False
    if not toolcalls.used(body):
        return False if foreign else None
    if foreign and not (cand.calls and quality.language_ok(lang, base.text) is False):
        return False                                        # a "one moment" next to a call may be the app's own habit
    if toolcalls.flaw(cand.calls, body) and not toolcalls.flaw(base.calls, body):
        return False
    quiet = cand.text.strip() in ("", base.text.strip())    # new words next to the same call still need a judge
    return True if cand.calls and quiet and toolcalls.same(base.calls, cand.calls) else None


def http_caller(client, claude):
    """Calls a model through the router's own connections. `claude` returns the Anthropic client for a model."""
    async def call(m: Model, messages: list, body: dict) -> quality.Reply:
        keep = {k: body[k] for k in ("temperature", "top_p", "max_tokens", "max_completion_tokens", "stop",
                                     "reasoning_effort", "tools", "tool_choice", "parallel_tool_calls")
                if body.get(k) is not None}
        req = {**keep, "messages": messages}
        try:
            if m.provider == "anthropic":
                status, data = await anthropic_adapter.complete(
                    claude(m), anthropic_adapter.to_anthropic(req, m.upstream, m.prompt_cache), m.name)
            else:
                h = {"Content-Type": "application/json"}
                key = os.environ.get(m.api_key_env) if m.api_key_env else None
                if key:
                    h["Authorization"] = f"Bearer {key}"
                r = await client.post(f"{m.base_url}/chat/completions", json={**req, "model": m.upstream}, headers=h)
                status, data = r.status_code, r.json()
            if status >= 400:
                return quality.Reply(error=f"HTTP {status}")
            u = data.get("usage") or {}
            text, calls = shown(data)
            return quality.Reply(text, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0),
                                 None if text.strip() or calls else EMPTY, calls)
        except Exception as e:  # noqa: BLE001 - a failed check must never disturb the router
            return quality.Reply(error=type(e).__name__)
    return call


def shown(data: dict) -> tuple[str, tuple[toolcalls.Call, ...]]:
    """What the app gets from a chat completion: the text without a thinking model's reasoning, and the tool calls."""
    m = data["choices"][0]["message"]
    text = m.get("content")
    return text if isinstance(text, str) else "", toolcalls.read(m)


def export(cfg: Config, store: Store) -> dict:
    """Counts and sums only: enough to plan the next step and to recompute the saving."""
    from .. import __version__

    out = {"schema": 1, "yaptax": __version__, "baseline": cfg.baseline, "judge": cfg.judge,
           "models": {m.name: {"tokenizer": m.tokenizer, "upstream": m.upstream, "input_per_million": m.input_per_million,
                               "output_per_million": m.output_per_million} for m in cfg.models.values()}}
    out.update(store.ap_export())
    langs = {c["lang"] for c in out["cells"]}
    out["allowed"] = {lg: [m.name for m in cfg.allowed(lg.removesuffix(WITH_TOOLS))] for lg in sorted(langs)}
    return out


def merge(exports: list[dict]) -> dict:
    """Several servers of one team, as one. They must share a baseline."""
    if len({e["baseline"] for e in exports}) > 1:
        raise PolicyError("these exports have different baselines, so their savings can not be added")
    out = dict(exports[0])
    for k in ("cells", "checks", "estimates", "halts"):
        out[k] = [row for e in exports for row in e.get(k, [])]
    out["models"] = {n: m for e in exports for n, m in e["models"].items()}
    allowed: dict[str, list[str]] = {}
    for e in exports:
        for lg, names in e["allowed"].items():
            allowed[lg] = [n for n in allowed.get(lg, names) if n in names]
    out["allowed"] = allowed
    out["first"] = min((e["first"] for e in exports if e.get("first")), default=None)
    out["last"] = max((e["last"] for e in exports if e.get("last")), default=None)
    return out
