"""yaptax: measure the language tax in your own prompts.

    yaptax measure --text "मेरा ऑर्डर कहाँ है?"     try it on one sentence, no file needed
    yaptax measure prompts.jsonl                 tokens per language, and how many are language tax
    yaptax measure chats.csv --lang-field lang   use your own language labels
    yaptax measure hindi.txt --lang hi --spend 2000
    yaptax measure prompts.jsonl --tokenizers o200k,claude,gemini --sample 50
                                                 compare GPT, Claude and Gemini on your own text (your keys)
    yaptax slim prompts.jsonl --out slim.jsonl   cut wasted tokens without changing what prompts say
    yaptax providers --config openai,claude,gemini --out router.toml
                                                 a starter router config for the providers you use
    yaptax check prompts.jsonl --spend 2000      a short markdown Language Cost Check you can share
    yaptax ratios Tamil                          the Index's ratios for one language
    yaptax demo                                  the router on a fake provider, with a live savings dashboard
    yaptax quality --config router.toml prompts.jsonl --judge gpt-4o
                                                 do cheaper models answer as well, per language? writes rules
    yaptax router --config router.toml           the router in front of your real models (your own keys)
    yaptax mcp install                           use yaptax inside Claude Desktop (no API key); needs yaptax[mcp]
    yaptax skill                                 a Claude Skill .zip to upload in claude.ai (web, desktop, mobile)
    yaptax autopilot demo                        switch a language only when answers hold up, and prove the saving
    yaptax monitor demo                          see the live language-tax dashboard on sample traffic
    yaptax monitor                               measure your real traffic: a local proxy plus dashboard
                                                 (in Python, one line instead: client = yaptax.watch(OpenAI()))
    yaptax monitor report --days 7               the Language Tax Report from your own traffic

Everything runs on your machine. Your text is never uploaded to us. (The claude and gemini tokenizers send
the text being counted to Anthropic or Google, with your key, because those tokenizers are not public.)
Anonymous usage counts are off unless you turn them on: yaptax telemetry status
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator

from . import __version__, check, detect, index, providers, tokenizers, usage

TEXT_FIELDS = ("text", "prompt", "content", "input", "message", "query", "question")
LANG_FIELDS = ("lang", "language", "locale")


# ---------- reading records ----------


def _text_of(obj: dict, field: str | None) -> str | None:
    if field:
        v = obj.get(field)
        return v if isinstance(v, str) else None
    if isinstance(obj.get("messages"), list):  # chat format: join every message's text
        parts = [m.get("content") for m in obj["messages"] if isinstance(m, dict)]
        return "\n".join(p for p in parts if isinstance(p, str)) or None
    for f in TEXT_FIELDS:
        if isinstance(obj.get(f), str):
            return obj[f]
    return None


def _lang_of(obj: dict, field: str | None) -> str | None:
    for f in [field] if field else LANG_FIELDS:
        v = obj.get(f)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def _resolve_label(label: str) -> str:
    """hin_Deva, hi, Hindi, and locale forms like hi-IN or pt_BR."""
    try:
        return index.resolve(label).code
    except KeyError:
        if len(label) <= 6 and ("-" in label or "_" in label):
            return index.resolve(label.replace("_", "-").split("-")[0]).code
        raise


def read_records(path: str, text_field: str | None, lang_field: str | None) -> Iterator[tuple[str, str | None]]:
    """Yield (text, language label or None) from .jsonl, .json, .csv or plain text (one record per line)."""
    if path == "-":
        # Decode as UTF-8 ourselves: Windows consoles default to a legacy code page and would garble Hindi.
        raw = sys.stdin.buffer.read() if hasattr(sys.stdin, "buffer") else sys.stdin.read().encode("utf-8")
        for line in raw.decode("utf-8-sig", errors="replace").splitlines():
            if line.strip():
                yield line, None
        return
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        with p.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    raise SystemExit(f"{path}:{n}: not valid JSON ({e.msg})")
                if isinstance(obj, str):
                    yield obj, None
                elif isinstance(obj, dict) and (t := _text_of(obj, text_field)):
                    yield t, _lang_of(obj, lang_field)
    elif suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        for obj in data if isinstance(data, list) else [data]:
            if isinstance(obj, str):
                yield obj, None
            elif isinstance(obj, dict) and (t := _text_of(obj, text_field)):
                yield t, _lang_of(obj, lang_field)
    elif suffix in (".csv", ".tsv"):
        with p.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ","):
                if t := _text_of(row, text_field):
                    yield t, _lang_of(row, lang_field)
    else:
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield line.rstrip("\n"), None


# ---------- measuring ----------


def measure(records: Iterable[tuple[str, str | None]], toks: list[str], force_lang: str | None = None,
            sample: int | None = None) -> dict:
    """Tokens per language on each tokenizer. With `sample`, only the first N records of each language are counted
    (the rest are skipped and reported), which keeps API-counted tokenizers fast and within rate limits."""
    langs = index.languages()
    skipped = 0
    forced = index.resolve(force_lang).code if force_lang else None
    groups: dict[str, dict] = defaultdict(lambda: {"records": 0, "chars": 0, "how": set(), "tokens": defaultdict(int)})
    counters = {t: tokenizers.counter(t) for t in toks}
    bad_labels: set[str] = set()

    for text, label in records:
        if forced:
            code, how = forced, "given"
        elif label:
            try:
                code, how = _resolve_label(label), "labelled"
            except KeyError:
                bad_labels.add(label)
                code, how = detect.guess(text), "guessed"
        else:
            code, how = detect.guess(text), "guessed"
        g = groups[code]
        if sample and g["records"] >= sample:
            skipped += 1
            continue
        g["records"] += 1
        g["chars"] += len(text)
        g["how"].add(how)
        for t, count in counters.items():
            g["tokens"][t] += count(text)

    rows = []
    totals = {t: {"tokens": 0, "english_equivalent": 0.0} for t in toks}
    for code, g in sorted(groups.items(), key=lambda kv: -kv[1]["tokens"][toks[0]]):
        lang = langs.get(code)
        per_tok = {}
        for t in toks:
            n = g["tokens"][t]
            ratio = lang.ratios[t][0] if lang and t in lang.ratios else None
            eng = n / ratio if ratio else float(n)
            per_tok[t] = {
                "tokens": n,
                "index_ratio": ratio,
                "english_equivalent": round(eng),
                "extra_tokens": round(n - eng),
            }
            totals[t]["tokens"] += n
            totals[t]["english_equivalent"] += eng
        rows.append(
            {
                "language": code,
                "name": lang.name if lang else "Unknown (Latin script, not English-like)",
                "label": "/".join(sorted(g["how"])),
                "records": g["records"],
                "chars": g["chars"],
                "by_tokenizer": per_tok,
            }
        )
    summary = {}
    for t, v in totals.items():
        extra = v["tokens"] - v["english_equivalent"]
        summary[t] = {
            "tokens": v["tokens"],
            "english_equivalent": round(v["english_equivalent"]),
            "extra_tokens": round(extra),
            "tax_share": (extra / v["tokens"]) if v["tokens"] else 0.0,
        }
    return {"yaptax": __version__, "index": index.load()["version"], "languages": rows, "summary": summary,
            "unrecognised_labels": sorted(bad_labels), "sampled_per_language": sample, "skipped_records": skipped}


def router_ratios(res: dict, toks: list[str]) -> str:
    """token_ratios lines for router.toml: each non-Index tokenizer's tokens per o200k token, per language."""
    if "o200k" not in toks:
        return "# --router-ratios needs o200k in --tokenizers (ratios are relative to it)"
    out = []
    for t in toks:
        if t == "o200k" or t in index.tokenizer_ids():
            continue
        pairs = []
        for r in res["languages"]:
            base = r["by_tokenizer"]["o200k"]["tokens"]
            n = r["by_tokenizer"][t]["tokens"]
            if r["language"] != detect.UNKNOWN and base and n:
                pairs.append(f"{r['language']} = {n / base:.3f}")
        if pairs:
            out.append(f"# measured on {t} ({sum(x['records'] for x in res['languages']):,} records); paste into "
                       f"that model's [[models]] entry")
            out.append("token_ratios = { " + ", ".join(pairs) + " }")
    return "\n".join(out) or "# no tokenizer outside the Index to compute ratios for (try --tokenizers o200k,claude)"


# ---------- output ----------


def _table(header: list[str], rows: list[list[str]], right: set[int]) -> str:
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    def line(r: list[str]) -> str:
        return "  ".join(str(c).rjust(w) if i in right else str(c).ljust(w) for i, (c, w) in enumerate(zip(r, widths)))
    return "\n".join([line(header), "  ".join("-" * w for w in widths), *map(line, rows)])


def print_report(res: dict, toks: list[str], spend: float | None, out=None) -> None:
    out = out or sys.stdout
    head = ["Language", "Records", "Label"]
    for t in toks:
        head += [f"{t} tokens", f"{t} extra"]
    rows = []
    for r in res["languages"]:
        row = [f"{r['name']} ({r['language']})" if r["language"] != detect.UNKNOWN else r["name"], f"{r['records']:,}", r["label"]]
        for t in toks:
            b = r["by_tokenizer"][t]
            pct = b["extra_tokens"] / b["tokens"] if b["tokens"] else 0
            row += [f"{b['tokens']:,}", f"{pct:.0%}" if b["index_ratio"] else "n/a"]
        rows.append(row)
    print(_table(head, rows, right=set(range(1, len(head))) - {2}), file=out)
    print(file=out)
    for t in toks:
        s = res["summary"][t]
        print(
            f"{t}: {s['tokens']:,} tokens. The same meaning in English would take about {s['english_equivalent']:,}, "
            f"so about {s['extra_tokens']:,} ({s['tax_share']:.0%}) are language tax.",
            file=out,
        )
    if spend:
        s = res["summary"][toks[0]]
        print(
            f"\nAt {spend:,.0f} a month in API spend with this traffic mix, about {spend * s['tax_share']:,.0f} a month "
            f"pays for tokens English would not need (on {toks[0]}, at one price per token).",
            file=out,
        )
    if len(toks) > 1:
        print("\nFewest tokens on your text, per language:", file=out)
        for r in res["languages"]:
            best = min(toks, key=lambda t: r["by_tokenizer"][t]["tokens"])
            print(f"  {r['name']}: {best} ({r['by_tokenizer'][best]['tokens']:,})", file=out)
    notes = []
    if any("guessed" in r["label"] for r in res["languages"]):
        notes.append(
            "Some languages were guessed from the writing system (for example, all Devanagari is scored as Hindi). "
            "Pass --lang-field or --lang for exact results."
        )
    if any(r["language"] == detect.UNKNOWN for r in res["languages"]):
        notes.append("Latin-script text that does not look like English is counted but not scored. Label it to score it.")
    if res.get("skipped_records"):
        notes.append(f"Sampled: counted the first {res['sampled_per_language']:,} records per language and skipped "
                     f"{res['skipped_records']:,}. Totals cover the sampled records only.")
    if any(tokenizers.is_api(t) for t in toks):
        notes.append("claude and gemini have no Index ratios, so their extra-token columns show n/a; compare their "
                     "token counts with the other columns instead.")
    if res["unrecognised_labels"]:
        notes.append(f"Labels not recognised (guessed instead): {', '.join(res['unrecognised_labels'][:10])}")
    notes.append(
        "Extra tokens use the Language Cost Index's average ratio for each language, measured on 1,012 FLORES-200 "
        "sentences. Your own text can differ. Fewer tokens is not a cheaper model: prices and answer quality differ."
    )
    print("\nNotes:", file=out)
    for n in notes:
        print(f"  - {n}", file=out)


def print_ratios(lang: index.Language, out=None) -> None:
    out = out or sys.stdout
    data = index.load()
    rows = []
    for t in data["tokenizers"]:
        r, lo, hi = lang.ratios[t["id"]]
        rows.append([t["id"], t["models"], f"{r:.2f}x", f"{lo:.2f} to {hi:.2f}", f"{max(0, 1 - 1 / r):.0%}"])
    print(f"{lang.name} ({lang.code}): tokens for the same meaning, relative to English = 1\n", file=out)
    print(_table(["Tokenizer", "Used by", "Ratio", "95% interval", "Tax share"], rows, right={2, 3, 4}), file=out)
    print("\nTax share: the part of spend on this language that English would not need, at one price per token.", file=out)
    print(f"Source: Language Cost Index v{data['version']}, https://neurotitan.in/cost", file=out)


# ---------- entry point ----------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="yaptax", description="Measure the language tax in your own AI prompts.")
    ap.add_argument("--version", action="version", version=f"yaptax {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("measure", help="count tokens per language in a file of prompts")
    m.add_argument("file", nargs="?", help=".jsonl, .json, .csv, .tsv or text (one prompt per line); - for stdin")
    m.add_argument("--text", action="append", metavar="TEXT",
                   help="measure this text instead of a file (repeat for several); quote it")
    m.add_argument("--tokenizers", default=",".join(tokenizers.DEFAULT),
                   help=f"comma-separated, from: {', '.join(tokenizers.AVAILABLE)} (default: %(default)s)")
    m.add_argument("--text-field", help="field holding the text (default: text, prompt, content, ... or chat messages)")
    m.add_argument("--lang-field", help="field holding the language (default: lang, language or locale, if present)")
    m.add_argument("--lang", help="treat every record as this language (code like hi or hin_Deva, or a name)")
    m.add_argument("--spend", type=float, help="your monthly API spend for this traffic, to show the tax in money")
    m.add_argument("--json", action="store_true", help="print machine-readable JSON")
    m.add_argument("--sample", type=int, help="count at most this many records per language (default: all; 50 when "
                                              "claude or gemini is used)")
    m.add_argument("--router-ratios", action="store_true",
                   help="print token_ratios for router.toml (needs o200k plus claude or gemini in --tokenizers)")

    c = sub.add_parser("check", help="measure, then write a short markdown Language Cost Check")
    c.add_argument("file", nargs="?", help=".jsonl, .json, .csv, .tsv or text (one prompt per line); - for stdin")
    c.add_argument("--text", action="append", metavar="TEXT", help="check this text instead of a file (repeatable)")
    c.add_argument("--tokenizers", default=",".join(tokenizers.DEFAULT),
                   help="comma-separated; the first is the model you use today, the rest are the candidates "
                        f"(from: {', '.join(tokenizers.AVAILABLE)}; default: %(default)s)")
    c.add_argument("--text-field", help="field holding the text")
    c.add_argument("--lang-field", help="field holding the language")
    c.add_argument("--lang", help="treat every record as this language")
    c.add_argument("--spend", type=float, help="your monthly API spend for this traffic, for a rough savings range")
    c.add_argument("--title", help="heading of the report (default: Language Cost Check)")
    c.add_argument("--out", help="write the markdown to this file instead of printing it")
    c.add_argument("--sample", type=int, help="count at most this many records per language")

    sl = sub.add_parser("slim", help="cut wasted tokens from prompts without changing what they say")
    sl.add_argument("file", nargs="?", help=".jsonl, .json, .csv, .tsv or text (one prompt per line)")
    sl.add_argument("--text", action="append", metavar="TEXT", help="slim this text instead of a file (repeatable)")
    sl.add_argument("--out", help="write a slimmed copy (same format) to this file")
    sl.add_argument("--tokenizer", default="o200k", help="tokenizer to count savings with (default: %(default)s)")
    sl.add_argument("--text-field", help="field holding the text (default: text, prompt, ... or chat messages)")

    pv = sub.add_parser("providers", help="list ready-made router entries (OpenAI, Claude, Gemini, ...)")
    pv.add_argument("--config", help="comma-separated providers to write a starter router.toml for")
    pv.add_argument("--out", help="write the config to this file instead of printing it")

    te = sub.add_parser("telemetry", help="anonymous usage counts: status, on or off (off by default)")
    te.add_argument("action", nargs="?", default="status", choices=["status", "on", "off"])

    r = sub.add_parser("ratios", help="show the Index's ratios for one language")
    r.add_argument("language", help="code like ta or tam_Taml, or a name like Tamil")

    ro = sub.add_parser("router", help="run the router: an OpenAI-compatible endpoint that routes by language")
    ro.add_argument("--config", required=True, help="router TOML file (see examples/router.toml)")
    ro.add_argument("--host", default="127.0.0.1")
    ro.add_argument("--port", type=int, default=8787)

    de = sub.add_parser("demo", help="run the router against a fake provider and show the savings dashboard")
    de.add_argument("--port", type=int, default=8787, help="router port; the fake provider uses port+1")
    de.add_argument("--requests", type=int, default=34, help="demo requests to send (default %(default)s)")
    de.add_argument("--no-serve", action="store_true", help="print the summary and exit")
    de.add_argument("--open", action="store_true", help="open the dashboard in your browser")

    pl = sub.add_parser("autopilot", help="switch languages only when the answers hold up, and prove the saving")
    pl.add_argument("action", choices=["demo", "init", "export", "prove"],
                    help="demo: see it work, no keys; init: write a starter policy; export: counts only, no text; "
                         "prove: the saving, with its range")
    pl.add_argument("files", nargs="*", help="prove: exports to combine (default: this router's own database)")
    pl.add_argument("--config", help="router TOML file")
    pl.add_argument("--lang", help="init: the language to try, like hi or hin_Deva "
                                       "(leave out to switch nothing and only count)")
    pl.add_argument("--model", help="init: the model to try for it")
    pl.add_argument("--exposure", type=float, default=0.0,
                    help="init: share of conversations to switch (default 0: only check answers in the background)")
    pl.add_argument("--check", type=float, default=0.05, help="init: chance to check a request (default %(default)s)")
    pl.add_argument("--tools", action="store_true",
                    help="init: for this language's chats with tools, which are checked and switched apart from plain "
                         "ones; demo: show chats with tools")
    pl.add_argument("--add", action="store_true", help="init: keep what is already in the --out file")
    pl.add_argument("--out", help="write here instead of printing")

    q = sub.add_parser("quality", help="check that cheaper models answer as well, per language, and write router rules")
    q.add_argument("file", nargs="?", help="prompts (.jsonl, .json, .csv, .tsv or text); not needed with --demo")
    q.add_argument("--config", help="router TOML file: the baseline and candidate models, prices and key variables")
    q.add_argument("--judge", help="a model name from the config that compares answers (best: one not being compared)")
    q.add_argument("--per-language", type=int, default=20, help="prompts tested per language (default %(default)s)")
    q.add_argument("--min-pass", type=float, default=0.9,
                   help="share of prompts the judge must rate 'not worse' for a pass (default %(default)s)")
    q.add_argument("--system", help="system prompt to send with every prompt, as your app does")
    q.add_argument("--text-field", help="field holding the text")
    q.add_argument("--lang-field", help="field holding the language")
    q.add_argument("--out", help="write the markdown report here instead of printing it")
    q.add_argument("--rules", help="also write the router.toml rules to this file")
    q.add_argument("--pairs", help="write every prompt with both answers to this .jsonl, for your own review")
    q.add_argument("--workers", type=int, default=4, help="parallel requests (default %(default)s)")
    q.add_argument("--max-tokens", type=int, default=2048,
                   help="answer length cap per request; reasoning models need room to think (default %(default)s)")
    q.add_argument("--reasoning-effort", help="sent as reasoning_effort with every request, as your app does "
                                               "(e.g. none, low, medium, high, if your provider supports it)")
    q.add_argument("--demo", action="store_true", help="try it on the fake provider: no keys, nothing paid")

    mc = sub.add_parser("mcp", help="use yaptax inside Claude Desktop, Claude Code and other MCP apps (no API key)")
    mc.add_argument("action", nargs="?", default="serve", choices=["serve", "install", "config"],
                    help="install: add to Claude Desktop; config: print the JSON for other apps; serve (default): "
                         "run the server, as the app does")
    mc.add_argument("--config-path", help="Claude Desktop config file to edit (default: found automatically)")

    sk = sub.add_parser("skill", help="build a Claude Skill .zip to upload in the Claude app (claude.ai)")
    sk.add_argument("--out", default="yaptax-skill.zip", help="zip to write (default: %(default)s)")

    from .monitor import cli as monitor_cli

    monitor_cli.add_parser(sub)

    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # language names on consoles without UTF-8
    if args.cmd == "telemetry":
        if args.action != "status":
            usage.set_enabled(args.action == "on")
        print(usage.status_text())
        return 0
    if args.cmd == "mcp":
        from . import mcp_server

        try:  # no question here: an app starts this with stdin carrying the protocol
            return mcp_server.mcp_cmd(args.action, args.config_path)
        finally:
            usage.flush()
    usage.maybe_ask()
    usage.record(args.cmd)
    try:
        return _run(args)
    finally:
        usage.flush()


def _run(args) -> int:
    if args.cmd == "providers":
        try:
            text = providers.router_toml(args.config.split(",")) if args.config else providers.table()
        except KeyError as e:
            print(f"yaptax: {e.args[0]}", file=sys.stderr)
            return 2
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"yaptax: wrote {args.out}. Add prices and keys, then: yaptax router --config {args.out}",
                  file=sys.stderr)
        else:
            print(text)
        return 0
    if args.cmd == "slim":
        return _slim_cmd(args)
    if args.cmd == "monitor":
        from .monitor import cli as monitor_cli

        return monitor_cli.run(args)
    if args.cmd in ("router", "demo"):
        return _router_cmd(args)
    if args.cmd == "quality":
        return _quality_cmd(args)
    if args.cmd == "autopilot":
        return _autopilot_cmd(args)
    if args.cmd == "skill":
        from . import skill

        try:
            out = skill.build(args.out)
        except Exception as e:  # noqa: BLE001 - no network for the tokenizer files, unwritable path, ...
            print(f"yaptax: could not build the skill: {e}", file=sys.stderr)
            return 2
        print(f"yaptax: wrote {out} ({out.stat().st_size / 1e6:.1f} MB). In Claude: Settings > Capabilities > "
              "Skills > Upload skill, and choose this file (code execution must be on). Then ask Claude, e.g. "
              "\"How many tokens is this Hindi prompt, and how much is language tax?\"")
        return 0
    try:
        if args.cmd == "ratios":
            print_ratios(index.resolve(args.language))
            return 0
        toks = [t.strip() for t in args.tokenizers.split(",") if t.strip()]
        if not toks:
            raise KeyError("--tokenizers needs at least one tokenizer")
        sample = args.sample
        if sample is None and any(tokenizers.is_api(t) for t in toks):
            sample = 50
            print("yaptax: claude/gemini count through the provider's API, so this counts the first 50 records per "
                  "language (change with --sample).", file=sys.stderr)
        res = measure(_input_records(args), toks, args.lang, sample)
    except (KeyError, tokenizers.TokenizerUnavailable, FileNotFoundError) as e:
        print(f"yaptax: {e.args[0] if e.args else e}", file=sys.stderr)
        return 2
    if not res["languages"]:
        print("yaptax: no text found in the input", file=sys.stderr)
        return 1
    if args.cmd == "check":
        md = check.render(res, toks, args.spend, args.title)
        if args.out:
            Path(args.out).write_text(md, encoding="utf-8")
            print(f"yaptax: wrote {args.out}", file=sys.stderr)
        else:
            print(md)
        return 0
    if args.json:
        json.dump(res, sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        print_report(res, toks, args.spend)
    if getattr(args, "router_ratios", False):
        print("\n" + router_ratios(res, toks))
    return 0


def _input_records(args) -> Iterator[tuple[str, str | None]]:
    """Records from --text (one or more), or from the file argument."""
    if getattr(args, "text", None):
        if args.file:
            raise KeyError("give a file or --text, not both")
        return iter([(t, None) for t in args.text if t.strip()])
    if not args.file:
        raise KeyError("give a file of prompts, or try one sentence: --text \"your text\"")
    return read_records(args.file, args.text_field, args.lang_field)


def _slim_records(path: str, text_field: str | None):
    """(record, full text, system prompt) for each record, keeping the original object so it can be rewritten."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".jsonl", ".ndjson", ".json"):
        if suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            objs = data if isinstance(data, list) else [data]
        else:
            objs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        for obj in objs:
            if isinstance(obj, str):
                yield obj, obj, None
            elif isinstance(obj, dict):
                text = _text_of(obj, text_field)
                system = None
                if isinstance(obj.get("messages"), list):
                    system = "\n".join(m.get("content") for m in obj["messages"] if isinstance(m, dict)
                                       and m.get("role") in ("system", "developer")
                                       and isinstance(m.get("content"), str))
                if text:
                    yield obj, text, system or None
        return
    for text, _ in read_records(path, text_field, None):
        yield text, text, None


def _slim_cmd(args) -> int:
    from . import slim

    try:
        if args.text:
            if args.file:
                raise ValueError("give a file or --text, not both")
            items = [(t, t, None) for t in args.text if t.strip()]
        elif not args.file:
            raise ValueError("give a file of prompts, or try one sentence: --text \"your text\"")
        else:
            items = list(_slim_records(args.file, args.text_field))
        rep = slim.analyse(((t, s) for _, t, s in items), args.tokenizer)
    except (OSError, ValueError, tokenizers.TokenizerUnavailable) as e:
        print(f"yaptax: {e}", file=sys.stderr)
        return 2
    if not items:
        print("yaptax: no text found in the input", file=sys.stderr)
        return 1
    if args.out:
        out_items = []
        for obj, _, _ in items:
            if isinstance(obj, str):
                out_items.append(slim.slim_text(obj))
                continue
            new = dict(obj)
            if isinstance(new.get("messages"), list):
                new["messages"] = slim.slim_messages(new["messages"])
            for f in ([args.text_field] if args.text_field else TEXT_FIELDS):
                if isinstance(new.get(f), str):
                    new[f] = slim.slim_text(new[f])
                    break
            out_items.append(new)
        suffix = Path(args.file).suffix.lower()
        if suffix == ".json":
            text = json.dumps(out_items, ensure_ascii=False, indent=2)
        elif suffix in (".jsonl", ".ndjson"):
            text = "\n".join(json.dumps(o, ensure_ascii=False) for o in out_items) + "\n"
        else:
            if suffix in (".csv", ".tsv"):
                print("yaptax: slimmed copies of CSV/TSV are written as one text per line", file=sys.stderr)
            text = "\n".join(o.replace("\n", " ") for o in out_items) + "\n"
        Path(args.out).write_text(text, encoding="utf-8")
    print(slim.render(rep, args.out))
    return 0


def _router_cmd(args) -> int:
    try:
        import uvicorn

        from .router import config as rconfig
        from .router import demo
        from .router.server import create_app
    except ImportError:
        print("yaptax: the router needs extra packages: pip install 'yaptax[router]'", file=sys.stderr)
        return 2
    if args.cmd == "demo":
        demo.run(port=args.port, requests=args.requests, serve=not args.no_serve, open_browser=args.open)
        return 0
    try:
        cfg = rconfig.load(args.config)
    except (OSError, rconfig.ConfigError) as e:
        print(f"yaptax: {e}", file=sys.stderr)
        return 2
    missing = sorted({m.api_key_env for m in cfg.models.values() if m.api_key_env and not os.environ.get(m.api_key_env)})
    if missing:
        print(f"yaptax: warning: these key variables are not set: {', '.join(missing)}", file=sys.stderr)
    print(f"yaptax router on http://{args.host}:{args.port}  (OpenAI base URL: http://{args.host}:{args.port}/v1, "
          f"model 'yaptax-auto'; dashboard at /)")
    uvicorn.run(create_app(cfg), host=args.host, port=args.port, log_level="warning")
    return 0


def _autopilot_cmd(args) -> int:
    import json

    from . import proof
    try:
        from .router import autopilot, config as rconfig
        from .router.store import Store
    except ImportError:
        print("yaptax: autopilot needs extra packages: pip install 'yaptax[router]'", file=sys.stderr)
        return 2
    if args.action == "demo":
        from .router import autopilot_demo

        print("\n" + proof.receipt(autopilot_demo.run(tools=args.tools)))
        return 0
    try:
        if args.action == "prove" and args.files:
            counts = autopilot.merge([json.loads(Path(f).read_text(encoding="utf-8")) for f in args.files])
        else:
            if not args.config:
                print("yaptax: autopilot needs --config router.toml", file=sys.stderr)
                return 2
            cfg = rconfig.load(args.config)
            if args.action == "init":
                if bool(args.lang) != bool(args.model) or (args.tools and not args.lang):
                    print("yaptax: init needs --lang and --model together, for example --lang hi --model deepseek-v3",
                          file=sys.stderr)
                    return 2
                counts = {"schema": 1, "id": "local", "baseline": cfg.baseline, "languages": {}}
                old = {}
                if args.add and not args.out:
                    print("yaptax: --add needs --out, the policy file to add to", file=sys.stderr)
                    return 2
                if args.out and Path(args.out).exists():
                    try:
                        old = autopilot.kept(args.out, cfg)
                    except ValueError:
                        if args.add:         # without --add the file is replaced anyway
                            raise
                if args.add:
                    counts["languages"] = dict(old)
                if args.lang:
                    counts["languages"][index.resolve(args.lang).code + (proof.WITH_TOOLS if args.tools else "")] = {
                        "model": args.model, "exposure": args.exposure, "check": args.check,
                        "stop": autopilot.STOP_TOOLS if args.tools else autopilot.STOP}
                notes = autopilot.parse_policy(counts, cfg).notes
                if notes:
                    print(f"yaptax: {'; '.join(notes)}", file=sys.stderr)
                    return 2
                lost = sorted(set(old) - set(counts["languages"]))
                if lost:
                    print(f"yaptax: {args.out} no longer has {', '.join(lost)}. Use --add to keep what is there.",
                          file=sys.stderr)
            else:
                if not Path(cfg.database).exists():
                    print(f"yaptax: no router database at {cfg.database}. Run the router first.", file=sys.stderr)
                    return 1
                counts = autopilot.export(cfg, Store(cfg.database))
    except (OSError, ValueError, KeyError) as e:
        print(f"yaptax: {e.args[0] if isinstance(e, KeyError) and e.args else e}", file=sys.stderr)
        return 2
    text = proof.receipt(counts) if args.action == "prove" else json.dumps(counts, indent=1) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
        print(f"yaptax: wrote {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


def _quality_cmd(args) -> int:
    try:
        from .router import config as rconfig
        from .router import demo, quality
    except ImportError:
        print("yaptax: the quality check needs extra packages: pip install 'yaptax[router]'", file=sys.stderr)
        return 2
    mock = None
    try:
        if args.demo:
            port = 8799
            cfg = demo.demo_config(port)
            mock = demo._Server(demo.create_mock(cfg), port)
            mock.start()
            demo._wait(f"http://127.0.0.1:{port}/docs")
            records = [(p["text"], p["lang"]) for p in demo.prompts()]
            judge = None
        else:
            if not args.config or not args.file:
                print("yaptax: quality needs --config router.toml and a prompts file (or --demo)", file=sys.stderr)
                return 2
            cfg = rconfig.load(args.config)
            records = list(read_records(args.file, args.text_field, args.lang_field))
            judge = args.judge
            missing = sorted({m.api_key_env for m in cfg.models.values()
                              if m.api_key_env and not os.environ.get(m.api_key_env)})
            if missing:
                print(f"yaptax: warning: these key variables are not set: {', '.join(missing)}", file=sys.stderr)
        prompts = quality.group_prompts(records, args.per_language)
        if not prompts:
            print("yaptax: no text found in the input", file=sys.stderr)
            return 1
        n = sum(len(v) for v in prompts.values())
        print(f"yaptax: testing {n} prompts in {len(prompts)} language(s) against baseline {cfg.baseline!r}...",
              file=sys.stderr)
        extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None
        client = quality.Client(max_tokens=args.max_tokens or None, extra=extra)
        try:
            rows = quality.run(cfg, prompts, judge=judge, system=args.system, client=client, workers=args.workers)
        finally:
            client.close()
    except (OSError, KeyError, rconfig.ConfigError) as e:
        print(f"yaptax: {e.args[0] if isinstance(e, KeyError) and e.args else e}", file=sys.stderr)
        return 2
    finally:
        if mock is not None:
            mock.stop()
    md = quality.render(cfg, rows, judge, args.min_pass, args.per_language, demo=args.demo)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"yaptax: wrote {args.out}", file=sys.stderr)
    else:
        print(md)
    if args.rules:
        Path(args.rules).write_text(quality.rules_toml(cfg, rows, args.min_pass, judge is not None), encoding="utf-8")
        print(f"yaptax: wrote {args.rules}", file=sys.stderr)
    if args.pairs:
        Path(args.pairs).write_text(quality.pairs_jsonl(rows), encoding="utf-8")
        print(f"yaptax: wrote {args.pairs} (contains your prompts and answers; keep it private)", file=sys.stderr)
    return 0
