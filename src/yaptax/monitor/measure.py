"""Turn one AI call into language-tax numbers, without keeping any of its text.

The tax of a call is the tokens it used minus the tokens the same meaning would have needed in English. We get
the English equivalent from the Language Cost Index: a text in language L on tokenizer T takes ratio(L, T) times
the tokens of the same meaning in English, so its English equivalent is tokens / ratio(L, T).

We are conservative on purpose:
- each message is scored in its own language, so an English system prompt in front of a Hindi question is not
  counted as tax;
- text whose language we cannot tell (including most Latin-script languages other than English) counts as
  English: no tax claimed. Pass a language hint to score it;
- hidden reasoning tokens count as English;
- models whose tokenizer the Index does not cover (Claude, Gemini, ...) are scored with o200k's ratios and
  marked "approx".
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .. import detect, index, slim, tokenizers

MAX_SLIM_CHARS = 200_000  # skip the slim estimate on huge prompts; it is advice, not accounting

_O200K = ("gpt-4o", "chatgpt-4o", "gpt-4.1", "gpt-4.5", "gpt-5", "o1", "o3", "o4", "gpt-oss", "gpt-realtime",
          "gpt-audio", "computer-use")
_CL100K = ("gpt-4", "gpt-3.5", "text-embedding-3", "text-embedding-ada")


def model_tokenizer(model: str) -> tuple[str, bool]:
    """(Index tokenizer id, covered) for a model name. covered is False when the Index does not measure this
    model's tokenizer and o200k's ratios stand in for it."""
    m = (model or "").lower().rsplit("/", 1)[-1]
    if m.startswith(_O200K):
        return "o200k", True
    if m.startswith(_CL100K):
        return "cl100k", True
    if m.startswith("deepseek"):
        return "deepseek-v3", True
    if m.startswith(("qwen3", "qwen-3")):
        return "qwen3", True
    if "mistral" in m and "nemo" in m:
        return "mistral-nemo", True
    return "o200k", False


def ratio(lang: str, tok: str) -> float:
    """Tokens relative to English for this language on this tokenizer; 1.0 when unknown."""
    lang_row = index.languages().get(lang)
    if not lang_row:
        return 1.0
    r = lang_row.ratios.get(tok) or lang_row.ratios.get("o200k")
    return r[0] if r else 1.0


def resolve_hint(hint: str | None) -> str | None:
    if not hint:
        return None
    try:
        return index.resolve(hint).code
    except KeyError:
        return None


def _texts(content) -> list[str]:
    """Text from a message's content in any of the common shapes (OpenAI chat, Responses API, Anthropic)."""
    if isinstance(content, str):
        return [content]
    out = []
    if isinstance(content, list):
        for p in content:
            if isinstance(p, str):
                out.append(p)
            elif isinstance(p, dict) and isinstance(p.get("text"), str):
                out.append(p["text"])
    return out


def parts(messages=None, system=None, prompt=None) -> list[tuple[str, str]]:
    """(role, text) pairs from a request. messages: chat-style list; system: Anthropic's system or the Responses
    API's instructions; prompt: a plain string or list of strings (Responses API input, embeddings input)."""
    out: list[tuple[str, str]] = []
    for t in _texts(system):
        out.append(("system", t))
    if isinstance(prompt, str):
        out.append(("user", prompt))
    elif isinstance(prompt, list) and all(isinstance(x, str) for x in prompt):
        out.extend(("user", x) for x in prompt)
    elif isinstance(prompt, list):
        messages = list(messages or []) + prompt  # Responses API input given as a list of messages
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or "user"
        role = "system" if role == "developer" else role
        for t in _texts(m.get("content")):
            out.append((role, t))
    return [(r, t) for r, t in out if t]


@dataclass(frozen=True)
class Request:
    lang: str             # the users' language (from their own messages, or the hint)
    lang_source: str      # "hint", "guessed" or "unknown"
    tokenizer: str
    basis: str            # "index" when the Index covers the model's tokenizer, else "approx"
    english_share: float  # share of the prompt's tokens that English would also have needed
    slim_share: float     # share of the prompt's tokens `yaptax slim` would remove without changing meaning
    template: str         # 10-hex fingerprint of the system prompt, "" when there is none
    template_lang: str
    template_tokens: int  # o200k tokens of the system prompt; ledger.summary converts them to the model's


def analyse_request(pairs: list[tuple[str, str]], model: str, hint: str | None = None) -> Request:
    tok, covered = model_tokenizer(model)
    count = tokenizers.counter("o200k")
    hinted = resolve_hint(hint)
    user = "\n".join(t for r, t in pairs if r == "user")
    if hinted:
        lang, source = hinted, "hint"
    else:
        g = detect.guess(user or "\n".join(t for _, t in pairs))
        lang, source = (g, "unknown") if g == detect.UNKNOWN else (g, "guessed")

    weight = english = 0.0
    n_total = n_slim = 0
    chars = 0
    for role, text in pairs:
        n = count(text)
        L = hinted if (hinted and role == "user") else detect.guess(text)
        r_o, r_t = ratio(L, "o200k"), ratio(L, tok)
        weight += n * r_t / r_o      # this part's tokens on the model's tokenizer
        english += n / r_o           # the same meaning in English
        n_total += n
        chars += len(text)
        if chars <= MAX_SLIM_CHARS:
            n_slim += count(slim.slim_text(text))
        else:
            n_slim += n
    english_share = min(1.0, english / weight) if weight else 1.0
    slim_share = max(0.0, (n_total - n_slim) / n_total) if n_total else 0.0

    system = "\n".join(t for r, t in pairs if r == "system")
    if system:
        fp = hashlib.sha1(system.encode("utf-8")).hexdigest()[:10]
        t_lang = detect.guess(system)
        t_tokens = count(system)
    else:
        fp, t_lang, t_tokens = "", "", 0
    return Request(lang, source, tok, "index" if covered else "approx", english_share, slim_share, fp, t_lang,
                   t_tokens)


def answer_english_share(text: str, tok: str, req: Request) -> float:
    """Share of an answer's visible tokens that English would also have needed."""
    g = detect.guess(text) if text else detect.UNKNOWN
    if g == detect.UNKNOWN and req.lang_source == "hint":
        g = req.lang
    return 1.0 / ratio(g, tok) if g != detect.UNKNOWN else 1.0
