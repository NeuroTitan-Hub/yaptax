"""`yaptax quality`: does the cheaper model answer as well, language by language?

Sends the same prompts to the baseline model and to every cheaper candidate the router may use for that
language, then checks each candidate's answers four ways:

1. Answered: a non-empty reply, no error.
2. Right language: the reply is in the prompt's writing system, and a non-English prompt did not get an
   English reply. (A script check, not a full language identifier: Marathi and Hindi share a script.)
3. Not worse (optional, with --judge): a judge model compares the candidate's answer with the baseline's,
   twice with the order swapped to cancel position bias. Only "candidate better or tie" in both orders counts.
4. Cost: what each answer really cost, from the providers' own usage numbers and the config's prices.

The result is a markdown report and per-language `allow` rules for router.toml. Prompts and answers never
leave this machine except to the models in your config; nothing is sent to us.
"""

from __future__ import annotations

import math
import os
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import httpx

from .. import __version__, detect, index
from . import engine
from .config import Config, Model

JUDGE_PROMPT = """You compare two answers to the same user message. Judge which answer better serves the user:
correct, helpful, complete, and in the same language as the user's message. Ignore length unless it hurts
clarity.

User message:
<<<
{question}
>>>

Answer A:
<<<
{a}
>>>

Answer B:
<<<
{b}
>>>

Reply with exactly one word: A, B, or TIE."""


@dataclass
class Reply:
    text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None
    calls: tuple = ()        # tool calls, see toolcalls.py

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.text.strip())


@dataclass
class Pair:
    lang: str
    prompt: str
    model: str
    baseline: Reply
    candidate: Reply
    lang_ok: bool | None = None       # None: could not tell
    verdict: str | None = None        # "not_worse", "worse", "inconsistent", None (no judge or no answer)


@dataclass
class Row:
    lang: str
    model: str
    n: int = 0
    answered: int = 0
    lang_checked: int = 0
    lang_ok: int = 0
    judged: int = 0
    not_worse: int = 0
    cost: float = 0.0
    baseline_cost: float = 0.0
    pairs: list[Pair] = field(default_factory=list)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for k successes out of n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _script(code: str) -> str:
    return code.split("_")[-1] if "_" in code else code


def language_ok(expected: str, answer: str) -> bool | None:
    """True if the answer looks like the expected language's writing system, False if it clearly is not,
    None if we cannot tell (unknown expected language, or a Latin-script language we cannot tell apart)."""
    if expected == detect.UNKNOWN or not answer.strip():
        return None
    got = detect.guess(answer)
    if expected == "eng_Latn":
        return got == "eng_Latn" if got != detect.UNKNOWN else None
    if _script(expected) == "Latn":
        if got == "eng_Latn":
            return False      # a Spanish question answered in English
        return True if got == detect.UNKNOWN else _script(got) == "Latn"
    if got in (detect.UNKNOWN, "eng_Latn"):
        return False          # a Hindi question answered in Latin script
    if {_script(expected), _script(got)} <= {"Hans", "Jpan"}:
        return _script(expected) == _script(got)
    return _script(got) == _script(expected)


class Client:
    """Calls OpenAI-compatible chat endpoints with the config's base URLs and key variables."""

    def __init__(self, transport: httpx.BaseTransport | None = None, timeout: float = 300.0,
                 max_tokens: int | None = 2048, extra: dict | None = None, anthropic_clients: dict | None = None):
        self.http = httpx.Client(transport=transport, timeout=httpx.Timeout(timeout, connect=10.0))
        self.max_tokens = max_tokens
        self.extra = extra or {}   # e.g. {"reasoning_effort": "none"}, sent with every request
        self.claude_clients: dict = dict(anthropic_clients or {})  # model name -> anthropic.Anthropic

    def _claude_chat(self, m: Model, messages: list[dict], max_tokens: int | None) -> Reply:
        from . import anthropic_adapter

        try:
            if m.name not in self.claude_clients:
                import anthropic

                key = os.environ.get(m.api_key_env) if m.api_key_env else None
                self.claude_clients[m.name] = anthropic.Anthropic(api_key=key, base_url=m.base_url or None)
            body = {"messages": messages, "max_tokens": max_tokens or self.max_tokens or 2048, **self.extra}
            params = anthropic_adapter.to_anthropic(body, m.upstream)
            msg = self.claude_clients[m.name].messages.create(**params)
        except ImportError:
            return Reply(error="Claude models need: pip install 'yaptax[claude]'")
        except Exception as e:  # noqa: BLE001 - API errors become a failed reply, like HTTP errors below
            return Reply(error=f"{type(e).__name__}: {str(e)[:200]}")
        d = anthropic_adapter.from_anthropic(msg, m.name)
        text = d["choices"][0]["message"].get("content") or ""
        u = d["usage"]
        reply = Reply(text, u["prompt_tokens"], u["completion_tokens"])
        if not text.strip():
            reply.error = ("ran out of tokens before answering: raise --max-tokens"
                           if d["choices"][0]["finish_reason"] == "length" else "empty answer")
        return reply

    def chat(self, m: Model, messages: list[dict], max_tokens: int | None = None, temperature: float = 0.0) -> Reply:
        if m.provider == "anthropic":  # Claude: no temperature on current models
            return self._claude_chat(m, messages, max_tokens)
        h = {"Content-Type": "application/json"}
        key = os.environ.get(m.api_key_env) if m.api_key_env else None
        if key:
            h["Authorization"] = f"Bearer {key}"
        body = {"model": m.upstream, "messages": messages, "temperature": temperature, **self.extra}
        mt = max_tokens or self.max_tokens
        if mt:
            body["max_tokens"] = mt
        try:
            r = self.http.post(f"{m.base_url}/chat/completions", headers=h, json=body)
        except httpx.HTTPError as e:
            return Reply(error=f"{type(e).__name__}: {e}")
        if r.status_code >= 400:
            return Reply(error=f"HTTP {r.status_code}: {r.text[:200]}")
        try:
            d = r.json()
            choice = d["choices"][0]
            msg = choice["message"]
            text = msg.get("content") or ""
            u = d.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError) as e:
            return Reply(error=f"bad response: {e}")
        reply = Reply(text, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0))
        if not text.strip():
            thinking = bool(msg.get("reasoning") or msg.get("reasoning_content"))
            if choice.get("finish_reason") == "length":
                reply.error = ("ran out of tokens while thinking: raise --max-tokens or turn the model's thinking off"
                               if thinking else "ran out of tokens before answering: raise --max-tokens")
            else:
                reply.error = "empty answer"
        return reply

    def close(self) -> None:
        self.http.close()


def _parse_vote(text: str) -> str | None:
    """The judge's vote: the last standalone A, B or TIE in its reply ("**B**", "Answer: B", "tie")."""
    votes = re.findall(r"(?<![A-Za-z])(TIE|Tie|tie|A|B)(?![A-Za-z])", text or "")
    return votes[-1].upper() if votes else None


def judge_pair(client: Client, judge: Model, question: str, base: str, cand: str) -> str:
    """'not_worse', 'worse' or 'inconsistent', from two judgements with the answers' order swapped."""
    def ask(a: str, b: str) -> str | None:
        r = client.chat(judge, [{"role": "user", "content": JUDGE_PROMPT.format(question=question, a=a, b=b)}])
        return _parse_vote(r.text) if r.ok else None

    v1 = ask(base, cand)   # candidate is B
    v2 = ask(cand, base)   # candidate is A
    if v1 is None or v2 is None:
        return "inconsistent"
    ok1, ok2 = v1 in ("B", "TIE"), v2 in ("A", "TIE")
    if ok1 and ok2:
        return "not_worse"
    if not ok1 and not ok2:
        return "worse"
    return "inconsistent"


def group_prompts(records, per_language: int, seed: int = 0) -> dict[str, list[str]]:
    """records: (text, label or None) as yielded by cli.read_records. Up to per_language prompts per language."""
    groups: dict[str, list[str]] = defaultdict(list)
    for text, label in records:
        code = None
        if label:
            from ..cli import _resolve_label  # same label rules as `yaptax measure`
            try:
                code = _resolve_label(label)
            except KeyError:
                code = None
        groups[code or detect.guess(text)].append(text)
    rnd = random.Random(seed)
    out = {}
    for code, texts in groups.items():
        out[code] = texts if len(texts) <= per_language else rnd.sample(texts, per_language)
    return out


def run(cfg: Config, prompts: dict[str, list[str]], judge: str | None = None, system: str | None = None,
        client: Client | None = None, workers: int = 4) -> list[Row]:
    if judge is not None and judge not in cfg.models:
        raise KeyError(f"judge {judge!r} is not one of the config's models: {', '.join(cfg.models)}")
    own = client is None
    client = client or Client()
    base = cfg.models[cfg.baseline]
    jm = cfg.models[judge] if judge else None
    rows: dict[tuple[str, str], Row] = {}

    def msgs(p: str) -> list[dict]:
        return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}]

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for lang, texts in prompts.items():
                cands = [m for m in cfg.allowed(lang) if m.name != base.name]
                if not cands:
                    continue
                base_replies = list(pool.map(lambda p: client.chat(base, msgs(p)), texts))
                for m in cands:
                    row = rows.setdefault((lang, m.name), Row(lang, m.name))
                    replies = list(pool.map(lambda p, m=m: client.chat(m, msgs(p)), texts))
                    for b_r, c_r in zip(base_replies, replies):
                        if c_r.ok and b_r.ok:
                            row.cost += engine.cost(m, c_r.prompt_tokens, c_r.completion_tokens)
                            row.baseline_cost += engine.cost(base, b_r.prompt_tokens, b_r.completion_tokens)
                    # Judge only candidates that save money: the router never picks a dearer one.
                    use_judge = jm is not None and cheaper(row)

                    def score(args, m=m, lang=lang, use_judge=use_judge):
                        p, b, c = args
                        pair = Pair(lang, p, m.name, b, c)
                        if c.ok:
                            pair.lang_ok = language_ok(lang, c.text)
                            if use_judge and b.ok:
                                pair.verdict = judge_pair(client, jm, p, b.text, c.text)
                        return pair

                    for pair in pool.map(score, zip(texts, base_replies, replies)):
                        row.n += 1
                        row.pairs.append(pair)
                        if pair.candidate.ok:
                            row.answered += 1
                        if pair.lang_ok is not None:
                            row.lang_checked += 1
                            row.lang_ok += int(pair.lang_ok)
                        if pair.verdict is not None:
                            row.judged += 1
                            row.not_worse += int(pair.verdict == "not_worse")
    finally:
        if own:
            client.close()
    return sorted(rows.values(), key=lambda r: (r.lang, r.model))


def cheaper(row: Row) -> bool:
    """Did the candidate cost at least 0.5% less than the baseline on the same prompts?"""
    return row.baseline_cost > 0 and row.cost < row.baseline_cost * 0.995


def verdict(row: Row, min_pass: float, judged: bool) -> str:
    if row.n == 0 or row.answered / row.n < 0.95:
        return "fail: missing answers"
    if not cheaper(row):
        return "not cheaper"
    if row.lang_checked and row.lang_ok / row.lang_checked < 0.95:
        return "fail: wrong language"
    if not judged:
        return "unjudged"
    if row.judged == 0:
        return "fail: judge gave no verdicts"
    if row.not_worse / row.judged < min_pass:
        return "fail: worse answers"
    return "pass"


def _name(code: str) -> str:
    lang = index.languages().get(code)
    return f"{lang.name} ({code})" if lang else code


def rules_toml(cfg: Config, rows: list[Row], min_pass: float, judged: bool) -> str:
    by_lang: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_lang[r.lang].append(r)
    L = [f"# Per-language rules from `yaptax quality` (yaptax {__version__}). Paste into router.toml.",
         f"# Baseline {cfg.baseline!r} is always allowed. Candidates must answer, answer in the right language"
         + (f", and be judged not worse in at least {min_pass:.0%} of prompts." if judged else "."),
         ]
    if not judged:
        L.append("# No judge was used, so these rules only check answers and language. Review the pairs file first.")
    for lang in sorted(by_lang):
        if lang == detect.UNKNOWN:
            continue
        if not any(cheaper(r) for r in by_lang[lang]):
            continue          # nothing cheaper to allow: the router keeps the baseline anyway
        passed = [r.model for r in by_lang[lang] if verdict(r, min_pass, judged) == "pass"]
        unjudged = [r.model for r in by_lang[lang] if verdict(r, min_pass, judged) == "unjudged"]
        L += ["", f"[languages.{lang}]  # {_name(lang).split(' (')[0]}"]
        allow = [cfg.baseline] + passed
        if unjudged:
            L.append(f"# unjudged, review before adding: {', '.join(unjudged)}")
        L.append("allow = [" + ", ".join(f'"{m}"' for m in allow) + "]")
    return "\n".join(L) + "\n"


def _pct(k: int, n: int) -> str:
    if n == 0:
        return "n/a"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({k / n:.0%}, {lo:.0%} to {hi:.0%})"


def render(cfg: Config, rows: list[Row], judge: str | None, min_pass: float, per_language: int,
           demo: bool = False) -> str:
    judged = judge is not None
    L = ["# Answer quality check", ""]
    if demo:
        L += ["> Demo: the fake provider echoes each prompt back, so every answer is in the right language and the "
              "costs show only tokenizer differences. Run it with your own router.toml for real answers.", ""]
    L.append(f"Baseline (what you use today): `{cfg.baseline}`. Judge: "
             + (f"`{judge}`" if judged else "none (answers and language only)")
             + f". Up to {per_language} prompts per language, the same prompts for every model.")
    if judged and judge in {r.model for r in rows} | {cfg.baseline}:
        L += ["", f"Note: the judge `{judge}` is also one of the models being compared, and models can favour their "
                  "own answers. A judge outside the comparison is fairer."]
    L += ["", "| Language | Candidate | Answered | Right language | Judge: not worse | Cost vs baseline | Verdict |",
          "|---|---|---:|---:|---:|---:|---|"]
    for r in rows:
        cost = f"{(r.cost / r.baseline_cost - 1):+.0%}" if r.baseline_cost else "n/a"
        L.append(f"| {_name(r.lang)} | `{r.model}` | {r.answered}/{r.n} | {_pct(r.lang_ok, r.lang_checked)} | "
                 f"{_pct(r.not_worse, r.judged) if judged else 'not judged'} | {cost} | "
                 f"**{verdict(r, min_pass, judged)}** |")
    if not rows:
        L.append("| (no language had a cheaper candidate to test) | | | | | | |")
    L += ["", "Cost vs baseline uses each provider's own token counts for these answers and the prices in your "
              "config: -40% means the candidate cost 40% less than the baseline for the same prompts.",
          "", "## Rules for router.toml", "", "```toml", rules_toml(cfg, rows, min_pass, judged).rstrip(), "```",
          "", "## What this does not tell you", "",
          "- The judge is a model, not a person. Read some answer pairs yourself before trusting a pass.",
          "- Small samples are uncertain: the ranges in brackets are 95% intervals. 20 prompts per language is a "
          "first check, not proof.",
          "- The language check looks at the writing system. It catches English replies to Hindi or Spanish "
          "questions, but cannot tell Hindi from Marathi.",
          "- Only these prompts were tested. Tasks that need tools, long context or exact formats need their own check.",
          "", f"Made with yaptax {__version__}. https://neurotitan.in/cost", ""]
    return "\n".join(L)


def pairs_jsonl(rows: list[Row]) -> str:
    import json
    out = []
    for r in rows:
        for p in r.pairs:
            out.append(json.dumps({
                "lang": p.lang, "candidate": p.model, "prompt": p.prompt,
                "baseline_answer": p.baseline.text, "candidate_answer": p.candidate.text,
                "baseline_error": p.baseline.error, "candidate_error": p.candidate.error,
                "right_language": p.lang_ok, "judge": p.verdict,
            }, ensure_ascii=False))
    return "\n".join(out) + ("\n" if out else "")
