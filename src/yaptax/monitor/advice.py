"""What to change, from the monitor's own numbers: each tip says how many tokens it would have saved on the
traffic in the window, and how that number was reached."""

from __future__ import annotations

from .. import index

IN_USE = ("o200k", "cl100k", "qwen3", "deepseek-v3", "mistral-nemo")  # tokenizers of models people use today
MIN_CUT = 0.2      # a tokenizer switch is only worth a quality check when it cuts at least 20% of the tokens
MIN_SHARE = 0.005  # and saves at least 0.5% of all tokens in the window


def _tok_label(tok: str) -> str:
    for t in index.load()["tokenizers"]:
        if t["id"] == tok:
            return f"{tok} ({t['models']})"
    return tok


def _tip(kind: str, title: str, detail: str, tokens: float, s: dict) -> dict:
    total = s["total"]["tokens"] or 1
    m = s["month_factor"]
    return {"kind": kind, "title": title, "detail": detail, "tokens": tokens, "share_of_all": tokens / total,
            "month_tokens": tokens * m if m else None}


def build(s: dict) -> list[dict]:
    tips: list[dict] = []
    langs = index.languages()

    # 1. Languages whose text runs on a tokenizer that needs far more tokens than another one in use today.
    for row in s["languages"]:
        code = row["lang"]
        if code in ("eng_Latn", "unknown") or code not in langs:
            continue
        ratios = {t: langs[code].ratios[t][0] for t in IN_USE if t in langs[code].ratios}
        if not ratios:
            continue
        best = min(ratios, key=ratios.get)
        moved = []  # (tokenizer, tokens, cut)
        for tok, n in row.get("by_tokenizer", {}).items():
            cur = ratios.get(tok)
            if cur and best != tok and 1 - ratios[best] / cur >= MIN_CUT:
                moved.append((tok, n, 1 - ratios[best] / cur))
        if not moved:
            continue
        n_moved = sum(n for _, n, _ in moved)
        saved = sum(n * c for _, n, c in moved)
        if saved < MIN_SHARE * (s["total"]["tokens"] or 1):
            continue
        frm = "; ".join(f"{n:,} tokens on {_tok_label(t)} at {ratios[t]:.2f}x English" for t, n, _ in moved)
        tips.append(_tip(
            "tokenizer", f"{row['name']}: about {saved / n_moved:.0%} fewer tokens on {best}",
            f"{row['name']} traffic ran {frm}. On {_tok_label(best)} the same text takes {ratios[best]:.2f}x "
            f"(Language Cost Index). Fewer tokens is not automatically cheaper, because prices differ: compare "
            f"prices, check answers with `yaptax quality`, then let `yaptax router` send only {row['name']} "
            f"there.", saved, s))

    # 2. System prompts written in a costly language: the instructions themselves can be English.
    for t in s["templates"]:
        code = t["lang"]
        if code in ("", "eng_Latn", "unknown") or code not in langs:
            continue
        per_send = t["tokens"] - t["english_tokens"]
        r_t = t["tokens"] / t["english_tokens"] if t["english_tokens"] else 1.0
        if r_t <= 1.05 or per_send < 20:
            continue
        on = " and ".join(t["tokenizers"]) + (", on average" if len(t["tokenizers"]) > 1 else "")
        tips.append(_tip(
            "template", f"System prompt {t['template']} is in {t['name']}",
            f"It was sent {t['sends']:,} times, about {t['tokens']:,} tokens each. Written in English, the same "
            f"instructions would need about {per_send:,.0f} fewer tokens per call (Index ratio {r_t:.2f}x on "
            f"{on}). Keep the line \"answer in the user's language\", and check answers with "
            f"`yaptax quality` before switching.", per_send * t["sends"], s))

    # 3. Long system prompts that repeat but are rarely billed at the cached rate.
    for t in s["templates"]:
        if t["tokens"] < 1024 or t["sends"] < 5 or not t["prompt_tokens"]:
            continue
        cached_share = t["cached_tokens"] / (t["tokens"] * t["sends"])
        if cached_share >= 0.5:
            continue
        how = ("mark it with cache_control" if "anthropic" in t["providers"] else
               "keep it byte-for-byte identical at the very start of every request; OpenAI and Gemini cache "
               "repeated prefixes automatically above their minimum length")
        tips.append(_tip(
            "cache", f"System prompt {t['template']} repeats but is rarely cached",
            f"About {t['tokens']:,} tokens, sent {t['sends']:,} times, and only {cached_share:.0%} of it was "
            f"billed at the cached rate. To get the cached rate, {how}. Cached tokens still count as tokens, so "
            f"this saves money, not tokens: the figure is the tokens that would move to the cached rate.",
            t["tokens"] * t["sends"] * (1 - cached_share), s))

    # 4. Formatting waste `yaptax slim` removes with no change in meaning.
    tot = s["total"]
    if tot["prompt_tokens"] and tot["slim_tokens"] / tot["prompt_tokens"] >= 0.01:
        share = tot["slim_tokens"] / tot["prompt_tokens"]
        tips.append(_tip(
            "slim", f"{share:.1%} of prompt tokens are formatting waste",
            f"Pretty-printed JSON, \\uXXXX escapes, invisible characters and repeated spaces: about "
            f"{tot['slim_tokens']:,.0f} prompt tokens that carry no meaning. Turn on `slim = true` in the "
            f"router, or run `yaptax slim` on your prompt templates.", tot["slim_tokens"], s))

    tips.sort(key=lambda t: -t["tokens"])

    # Notes that change how far to trust the numbers, after the money tips.
    if s["unknown_share"] >= 0.2:
        tips.append({"kind": "note", "title": f"{s['unknown_share']:.0%} of calls: language not detected",
                     "detail": "The detector reads writing systems, so Spanish, French, Indonesian and other "
                               "Latin-script languages look alike and are scored as English (no tax counted). "
                               "Tag them for real numbers: watch(client, language=\"es\"), or send the header "
                               "x-yaptax-lang: es through the proxy.",
                     "tokens": 0.0, "share_of_all": 0.0, "month_tokens": None})
    if s["approx_share"] > 0:
        tips.append({"kind": "note", "title": f"{s['approx_share']:.0%} of calls use a tokenizer the Index "
                                              f"does not measure yet",
                     "detail": "Claude, Gemini and other models are scored with the GPT-4o tokenizer's ratios "
                               "(marked approx). To measure your own: yaptax measure FILE --tokenizers "
                               "o200k,claude (needs your API key).",
                     "tokens": 0.0, "share_of_all": 0.0, "month_tokens": None})
    return tips
