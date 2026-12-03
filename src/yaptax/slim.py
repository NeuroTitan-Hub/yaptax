"""`yaptax slim`: cut tokens from prompts without changing what they say.

Every rule here keeps the meaning; none rewrites words. They remove what tokenizers bill but models don't need:

    json       JSON written with \\uXXXX escapes (json.dumps' default) is rewritten with the real characters
               and no padding. A Hindi word escaped as \\u0939\\u093f... costs several times the tokens of the
               word itself, so this is often the biggest saving for non-English apps.
    invisible  zero-width spaces, byte-order marks, soft hyphens and word joiners. (Zero-width joiners and
               non-joiners are kept: Indic scripts and emoji need them.)
    unicode    NFC normalisation: the same characters, in their shortest standard form.
    spaces     trailing spaces, runs of blank lines, and runs of spaces inside a line. Leading indentation
               and everything inside ``` code fences is left alone.

Also reports, without changing anything, two habits that cost tokens on every request:
    - a system prompt written in a non-English language (the instructions cost the language tax each time;
      an English system prompt that says "answer in the user's language" usually does the same job), and
    - long system prompts repeated across requests (keep them identical and first, so the provider's prompt
      caching can bill them at its cached rate).
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from . import detect, index, tokenizers

RULES = ("json", "invisible", "unicode", "spaces")
INVISIBLE = dict.fromkeys(map(ord, "​⁠﻿­᠎"), None)
_FENCE = re.compile(r"(```.*?```)", re.S)
_JSON_FENCE = re.compile(r"```json\s*\n(.*?)\n```", re.S | re.I)
_INNER_SPACES = re.compile(r"(?<=\S)[ \t]{2,}(?=\S)")
_ESCAPE = re.compile(r"\\u[0-9a-fA-F]{4}")


def _compact_json(s: str) -> str | None:
    try:
        obj = json.loads(s)
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, (dict, list)):
        return None
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


_DECODER = json.JSONDecoder()
MAX_JSON_TRIES = 500  # bounds the work on text full of brackets that are not JSON


def _split_json(text: str, compact: bool) -> list[tuple[str, bool]]:
    """Split prose into (piece, is_json) parts, finding JSON objects and arrays embedded anywhere in it.
    With compact=True each JSON part is rewritten without escapes or padding."""
    out: list[tuple[str, bool]] = []
    pos = tries = 0
    i = 0
    while i < len(text) and tries < MAX_JSON_TRIES:
        if text[i] in "{[":
            tries += 1
            try:
                obj, end = _DECODER.raw_decode(text, i)
            except (ValueError, RecursionError):
                obj, end = None, i
            if isinstance(obj, (dict, list)) and obj and end - i > 2:
                if i > pos:
                    out.append((text[pos:i], False))
                raw = text[i:end]
                out.append((json.dumps(obj, ensure_ascii=False, separators=(",", ":")) if compact else raw, True))
                pos = i = end
                continue
        i += 1
    if pos < len(text):
        out.append((text[pos:], False))
    return out


def _slim_prose_spaces(text: str, more_follows: bool = False, after_json: bool = False) -> str:
    """more_follows: the text continues on the same line (with JSON), so its last line has no line end to trim;
    a run of spaces there becomes one space instead of none. after_json: the first line starts mid-line, after
    JSON, so a run of spaces at its start is collapsed too (not kept as indentation)."""
    lines = text.split("\n")
    last = len(lines) - 1
    out = []
    for i, ln in enumerate(lines):
        ln = re.sub(r"[ \t]{2,}$", " ", ln) if (more_follows and i == last) else ln.rstrip()
        if after_json and i == 0:
            ln = re.sub(r"^[ \t]{2,}", " ", ln)
        out.append(_INNER_SPACES.sub(" ", ln))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))


def slim_text(text: str, rules: tuple[str, ...] = RULES) -> str:
    """Apply the rules. Code fences are left alone (except ```json ones, which are compacted), and spaces inside
    JSON string values are never touched."""
    if "spaces" in rules:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    pieces: list[str] = []
    for n, part in enumerate(_FENCE.split(text)):
        if n % 2:  # a ``` code fence
            if "json" in rules and part[3:7].lower() == "json":
                part = _JSON_FENCE.sub(lambda m: "```json\n" + (_compact_json(m.group(1)) or m.group(1)) + "\n```",
                                       part)
            pieces.append(part)
            continue
        out = []
        split = _split_json(part, "json" in rules)
        for k, (piece, is_json) in enumerate(split):
            if not is_json and "spaces" in rules:
                piece = _slim_prose_spaces(piece, more_follows=k + 1 < len(split), after_json=k > 0)
            out.append(piece)
        pieces.append("".join(out))
    text = "".join(pieces)
    if "invisible" in rules:
        text = text.translate(INVISIBLE)
    if "unicode" in rules:
        text = unicodedata.normalize("NFC", text)
    return text


def slim_messages(messages: list, rules: tuple[str, ...] = RULES) -> list:
    """A copy of OpenAI-style chat messages with every text part slimmed. Non-text parts are kept as they are."""
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            out.append(m)
            continue
        c = m.get("content")
        if isinstance(c, str):
            m = {**m, "content": slim_text(c, rules)}
        elif isinstance(c, list):
            m = {**m, "content": [{**p, "text": slim_text(p["text"], rules)}
                                  if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
                                  else p for p in c]}
        out.append(m)
    return out


@dataclass
class Report:
    tokenizer: str
    records: int = 0
    before: int = 0
    after: int = 0
    by_rule: Counter = field(default_factory=Counter)  # tokens saved by each rule alone
    escaped_records: int = 0
    system_prompts: Counter = field(default_factory=Counter)   # system text -> times seen
    system_tokens: dict = field(default_factory=dict)          # system text -> tokens

    @property
    def saved(self) -> int:
        return self.before - self.after

    @property
    def share(self) -> float:
        return self.saved / self.before if self.before else 0.0


def analyse(texts_and_systems, tok: str = "o200k") -> Report:
    """texts_and_systems yields (full text, system prompt or None) per record."""
    count = tokenizers.counter(tok)
    rep = Report(tok)
    for text, system in texts_and_systems:
        rep.records += 1
        n0 = count(text)
        rep.before += n0
        rep.after += count(slim_text(text))
        for rule in RULES:
            rep.by_rule[rule] += n0 - count(slim_text(text, (rule,)))
        if _ESCAPE.search(text):
            rep.escaped_records += 1
        if system and system.strip():
            rep.system_prompts[system] += 1
            if system not in rep.system_tokens:
                rep.system_tokens[system] = count(slim_text(system))  # after slimming, so tips don't double count
    return rep


def tips(rep: Report) -> list[str]:
    out = []
    langs = index.languages()
    by_lang: dict[str, list[int]] = {}  # language -> [records, tokens]
    for system, seen in rep.system_prompts.items():
        code = detect.guess(system)
        lang = langs.get(code)
        if lang and code != "eng_Latn" and rep.tokenizer in lang.ratios and lang.ratios[rep.tokenizer][0] > 1.05:
            agg = by_lang.setdefault(code, [0, 0])
            agg[0] += seen
            agg[1] += rep.system_tokens[system] * seen
    for code, (seen, n) in sorted(by_lang.items(), key=lambda kv: -kv[1][1]):
        lang = langs[code]
        r = lang.ratios[rep.tokenizer][0]
        saved = n - n / r
        out.append(
            f"{seen:,} records have a system prompt in {lang.name} ({n:,} tokens in all). Written in English, the "
            f"same instructions would take about {n / r:,.0f} tokens on {rep.tokenizer} (Index ratio {r:.2f}x): "
            f"about {saved:,.0f} fewer ({1 - 1 / r:.0%} of system-prompt tokens). Keep the instruction \"answer in the "
            f"user's language\" and check answers with `yaptax quality` before switching.")
    for system, seen in rep.system_prompts.most_common(3):
        n = rep.system_tokens[system]
        if seen >= 2 and n >= 1024:
            out.append(
                f"A {n:,}-token system prompt repeats in {seen:,} records. Keep it byte-for-byte identical and at the "
                f"start of every request so provider prompt caching can bill it at the cached rate (automatic on "
                f"OpenAI and Gemini above their minimum length; on Claude, mark it with cache_control).")
    if rep.escaped_records:
        out.append(f"{rep.escaped_records:,} records contain \\uXXXX escapes. If your code builds prompts with "
                   f"json.dumps, pass ensure_ascii=False to stop paying for them at the source.")
    return out


def render(rep: Report, out_path: str | None = None) -> str:
    lines = [f"yaptax slim: {rep.records:,} records, {rep.before:,} tokens on {rep.tokenizer} before, "
             f"{rep.after:,} after: {rep.saved:,} fewer ({rep.share:.1%}), with the same meaning.", ""]
    lines.append("Saved by each rule on its own (they overlap, so these can add up to more than the total):")
    for rule in RULES:
        lines.append(f"  {rule:<10} {rep.by_rule[rule]:>10,} tokens")
    t = tips(rep)
    if t:
        lines += ["", "Habits that cost tokens on every request (not changed by slim):"]
        lines += [f"  - {x}" for x in t]
    lines.append("")
    lines.append(f"Slimmed copy written to {out_path}." if out_path else
                 "Nothing was changed. Add --out FILE for a slimmed copy, or set slim = true in router.toml to slim "
                 "every request on the way through.")
    return "\n".join(lines)
