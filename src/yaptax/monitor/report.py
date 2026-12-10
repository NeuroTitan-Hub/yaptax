"""The monitor's report: a markdown Language Tax Report from the ledger's summary. This is the audit deliverable."""

from __future__ import annotations

from datetime import datetime


def _n(x: float) -> str:
    return f"{x:,.0f}"


def _usd(x: float | None) -> str:
    if x is None:
        return "n/a"
    return f"${x:,.2f}" if x >= 1 else f"${x:,.4f}"


def _when(ts: float | None) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else "n/a"


def render(s: dict, title: str | None = None) -> str:
    t = s["total"]
    L = [f"# {title or 'Language Tax Report'}", ""]
    scope = f" for app `{s['app']}`" if s.get("app") else ""
    L.append(f"Traffic measured by yaptax monitor{scope}: the last {s['days']:g} days "
             f"({_when(s['first_call'])} to {_when(s['last_call'])}, local time).")
    L.append("")
    if not t["calls"]:
        L.append("No calls recorded in this window yet. Wrap your client with `yaptax.watch(client)`, or point "
                 "your base URL at `yaptax monitor`, and run some traffic.")
        return "\n".join(L) + "\n"

    L.append("## Summary")
    L.append("")
    L.append(f"- **Calls:** {t['calls']:,} ({s['failed']:,} failed calls not counted)")
    L.append(f"- **Tokens:** {_n(t['tokens'])} ({_n(t['prompt_tokens'])} in, {_n(t['completion_tokens'])} out)")
    L.append(f"- **Language tax:** {_n(t['tax_tokens'])} tokens, **{t['tax_share']:.1%}** of all tokens. The same "
             f"meaning in English would have needed about {_n(t['english_tokens'])}.")
    if t["cost"] is not None:
        part = "" if t["priced_calls"] == t["calls"] else f" (on the {t['priced_calls']:,} calls with a price set)"
        L.append(f"- **Spend:** {_usd(t['cost'])}, of which language tax {_usd(t['tax_cost'])}{part}. Prices are "
                 f"your own (`yaptax monitor price`); cached input is priced at the full rate.")
    if s["month_factor"]:
        m = s["month_factor"]
        line = f"- **At this rate for 30 days:** about {_n(t['tax_tokens'] * m)} tax tokens"
        if t["tax_cost"] is not None:
            line += f", {_usd(t['tax_cost'] * m)}"
        L.append(line + " (a projection of this window's traffic, not a forecast).")
    L.append("")

    L.append("## By language")
    L.append("")
    L.append("| Language | Calls | Tokens | Tax tokens | Tax share | Models |")
    L.append("|---|---:|---:|---:|---:|---|")
    for r in s["languages"]:
        mark = "" if not r["approx"] else (" (approx)" if r["approx_share"] >= 1 else
                                           f" ({r['approx_share']:.0%} approx)")
        L.append(f"| {r['name']}{mark} | {r['calls']:,} | {_n(r['tokens'])} | {_n(r['tax_tokens'])} | "
                 f"{r['tax_share']:.1%} | {', '.join(r['models'][:4])} |")
    L.append("")

    if len(s["apps"]) > 1 or (s["apps"] and s["apps"][0]["app"] != "(no label)"):
        L.append("## By app")
        L.append("")
        L.append("| App | Calls | Tokens | Tax share |")
        L.append("|---|---:|---:|---:|")
        for r in s["apps"]:
            L.append(f"| {r['app']} | {r['calls']:,} | {_n(r['tokens'])} | {r['tax_share']:.1%} |")
        L.append("")

    L.append("## By model")
    L.append("")
    L.append("| Model | Tokenizer | Calls | Tokens | Tax share | Spend |")
    L.append("|---|---|---:|---:|---:|---:|")
    for r in s["models"]:
        tok = r["tokenizer"] + (" (approx)" if r["basis"] == "approx" else "")
        L.append(f"| {r['model']} | {tok} | {r['calls']:,} | {_n(r['tokens'])} | {r['tax_share']:.1%} | "
                 f"{_usd(r['cost'])} |")
    L.append("")

    if s["templates"]:
        L.append("## System prompts (fingerprints only; the text is never stored)")
        L.append("")
        L.append("| Fingerprint | Language | Tokens | Sends | Cached tokens |")
        L.append("|---|---|---:|---:|---:|")
        for r in s["templates"][:10]:
            L.append(f"| `{r['template']}` | {r['name']} | {r['tokens']:,} | {r['sends']:,} | "
                     f"{_n(r['cached_tokens'])} |")
        L.append("")

    tips = [a for a in s["advice"] if a["kind"] != "note"]
    notes = [a for a in s["advice"] if a["kind"] == "note"]
    L.append("## What to change")
    L.append("")
    if not tips:
        L.append("Nothing worth changing was found in this window.")
    for i, a in enumerate(tips, 1):
        size = f"about {_n(a['tokens'])} tokens in this window ({a['share_of_all']:.1%} of all tokens)"
        if a["month_tokens"]:
            size += f", about {_n(a['month_tokens'])} a month at this rate"
        L.append(f"{i}. **{a['title']}.** {a['detail']} *Size: {size}.*")
    L.append("")
    if notes:
        L.append("## Notes on accuracy")
        L.append("")
        for a in notes:
            L.append(f"- **{a['title']}.** {a['detail']}")
        L.append("")

    L.append("## Method")
    L.append("")
    L.append("- Token counts are the provider's own usage numbers"
             + (f"; for {s['estimated_usage_share']:.0%} of calls the provider sent none and yaptax counted the "
                f"text itself" if s["estimated_usage_share"] else "") + ".")
    L.append("- The English equivalent of each message uses the Language Cost Index v0 ratio for its language and "
             "the model's tokenizer (204 languages, 8 tokenizers, 1,012 FLORES-200 sentences; "
             "https://neurotitan.in/cost). Each message is scored in its own language, so an English system "
             "prompt is not counted as tax.")
    L.append("- Conservative by design: text whose language is not detected counts as English, and hidden "
             "reasoning tokens count as English.")
    L.append("- Privacy: only counts are stored, in a SQLite file on this machine. No prompt or answer text is "
             "kept, and nothing is sent anywhere.")
    L.append("")
    L.append(f"_Generated {_when(s['generated'])} by yaptax monitor._")
    return "\n".join(L) + "\n"
