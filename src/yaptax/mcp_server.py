"""`yaptax mcp`: yaptax inside Claude Desktop, Claude Code and other MCP apps. No API key needed.

The app starts this server on your machine and Claude calls its tools when you ask things like
"how many tokens does this Hindi prompt cost?", "slim this prompt" or "which model is cheapest for Tamil?".
Everything is counted locally with the same tokenizers and Index data as the CLI; your text does not leave
your machine (unless you ask for the claude or gemini tokenizers, which count through those providers with
your own key, as in the CLI).

    yaptax mcp install     add yaptax to Claude Desktop (then restart Claude Desktop)
    yaptax mcp config      print the JSON to paste into any other MCP app
    yaptax mcp             run the server (the app does this for you)

Needs: pip install "yaptax[mcp]"
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from . import __version__, detect, index, tokenizers, usage

NAME = "yaptax"
LOCAL_DEFAULT = ["o200k", "cl100k"]
LEGACY = {"bloom", "gpt2", "utf8-bytes"}  # in the Index for comparison; not tokenizers of models people deploy
MAX_FILE_RECORDS = 5000

INSTRUCTIONS = (
    "yaptax measures the 'language tax': the extra tokens a language other than English costs for the same "
    "meaning, and cuts wasted tokens from prompts without changing what they say. Use measure_text for a "
    "prompt or message the user pastes, measure_file for a file of prompts on this computer, slim_prompt to "
    "shorten a prompt losslessly, language_ratios to compare tokenizers for one language, and "
    "language_tax_report for the user's own recorded traffic (from yaptax monitor or yaptax.watch). Counts are "
    "exact for the GPT tokenizers (o200k: GPT-4o/4.1/5, o3; cl100k: GPT-4/3.5); English equivalents come from "
    "the Language Cost Index averages. Claude and Gemini counts need the user's API key and are optional. "
    "Report numbers as the tool gives them and pass on its notes."
)


# ---------- the tools (plain functions, so they can be tested without an MCP client) ----------


def _toks(tokenizer_list: list[str] | None) -> list[str]:
    toks = [t.strip() for t in (tokenizer_list or LOCAL_DEFAULT) if t and t.strip()]
    return toks or list(LOCAL_DEFAULT)


def _summary(res: dict, toks: list[str]) -> dict:
    out = {"tokenizers": {}, "languages": []}
    for t in toks:
        s = res["summary"][t]
        out["tokenizers"][t] = {
            "used_by": _used_by(t),
            "tokens": s["tokens"],
            "english_equivalent": s["english_equivalent"],
            "extra_tokens": s["extra_tokens"],
            "language_tax_share": f"{s['tax_share']:.0%}",
        }
    for r in res["languages"]:
        row = {"language": r["name"], "code": r["language"], "records": r["records"], "detected_by": r["label"],
               "tokens": {t: r["by_tokenizer"][t]["tokens"] for t in toks}}
        b = r["by_tokenizer"][toks[0]]
        if b["index_ratio"] and b["tokens"]:
            row["language_tax_share"] = f"{b['extra_tokens'] / b['tokens']:.0%}"
        best = min(toks, key=lambda t: r["by_tokenizer"][t]["tokens"])
        row["fewest_tokens"] = best
        out["languages"].append(row)
    return out


def _used_by(tok: str) -> str:
    for t in index.load()["tokenizers"]:
        if t["id"] == tok:
            return t["models"]
    api = tokenizers.split_api(tok)
    return api[1] if api else tok


def _notes(res: dict, toks: list[str]) -> list[str]:
    notes = []
    if any("guessed" in r["label"] for r in res["languages"]):
        notes.append("The language was guessed from the writing system (all Devanagari is scored as Hindi, for "
                     "example). Pass `language` for an exact result.")
    if any(r["language"] == detect.UNKNOWN for r in res["languages"]):
        notes.append("Latin-script text that does not look like English is counted but not scored; pass `language`.")
    if any(tokenizers.is_api(t) for t in toks):
        notes.append("claude and gemini have no Index ratio, so compare their token counts with the GPT columns.")
    notes.append("English equivalents use the Language Cost Index average for each language (1,012 FLORES-200 "
                 "sentences); a given text can differ. Fewer tokens is not automatically cheaper: prices differ.")
    return notes


def measure_text(text: str, language: str | None = None, tokenizer_list: list[str] | None = None) -> dict:
    """Tokens a text costs, its language, and how many of those tokens are language tax."""
    from .cli import measure

    if not text or not text.strip():
        raise ValueError("text is empty")
    toks = _toks(tokenizer_list)
    res = measure([(text, None)], toks, language)
    s = res["summary"][toks[0]]
    lang = res["languages"][0]["name"] if res["languages"] else "unknown"
    headline = (f"{lang}: {s['tokens']:,} tokens on {toks[0]} ({_used_by(toks[0])}). The same meaning in English "
                f"would take about {s['english_equivalent']:,}, so about {s['extra_tokens']:,} "
                f"({s['tax_share']:.0%}) are language tax.")
    return {"headline": headline, **_summary(res, toks), "notes": _notes(res, toks)}


def measure_file(path: str, language: str | None = None, tokenizer_list: list[str] | None = None,
                 text_field: str | None = None, lang_field: str | None = None, sample: int | None = None) -> dict:
    """Tokens per language across a file of prompts (.jsonl, .json, .csv, .tsv or text), with a cost check."""
    from itertools import islice

    from .cli import measure, read_records

    p = Path(os.path.expanduser(path))
    if not p.is_file():
        raise FileNotFoundError(f"no file at {p}")
    toks = _toks(tokenizer_list)
    if sample is None and any(tokenizers.is_api(t) for t in toks):
        sample = 50
    records = islice(read_records(str(p), text_field, lang_field), MAX_FILE_RECORDS)
    res = measure(records, toks, language, sample)
    if not res["languages"]:
        raise ValueError("no text found in the file")
    out = {"file": str(p), **_summary(res, toks), "notes": _notes(res, toks)}
    if sum(r["records"] for r in res["languages"]) + res.get("skipped_records", 0) >= MAX_FILE_RECORDS:
        out["notes"].insert(0, f"Read the first {MAX_FILE_RECORDS:,} records only. For the whole file run: "
                               f"yaptax measure \"{p}\"")
    return out


def slim_prompt(text: str, tokenizer: str = "o200k") -> dict:
    """A shorter copy of a prompt with the same meaning, and the tokens saved."""
    from . import slim

    if not text or not text.strip():
        raise ValueError("text is empty")
    rep = slim.analyse([(text, None)], tokenizer)
    slimmed = slim.slim_text(text)
    return {
        "slimmed": slimmed,
        "changed": slimmed != text,
        "tokens_before": rep.before,
        "tokens_after": rep.after,
        "tokens_saved": rep.saved,
        "saved_share": f"{rep.share:.1%}",
        "saved_by_rule": {k: v for k, v in rep.by_rule.items() if v},
        "rules": "JSON unescaped and compacted, invisible characters removed, Unicode NFC, extra spaces "
                 "collapsed (code fences untouched). Words are never rewritten.",
        "tips": slim.tips(rep),
    }


def language_ratios(language: str) -> dict:
    """How many tokens a language needs for the same meaning as English, on each tokenizer in the Index."""
    lang = index.resolve(language)
    data = index.load()
    rows = []
    for t in data["tokenizers"]:
        r, lo, hi = lang.ratios[t["id"]]
        rows.append({"tokenizer": t["id"], "used_by": t["models"], "ratio_vs_english": round(r, 2),
                     "interval_95": [round(lo, 2), round(hi, 2)], "language_tax_share": f"{max(0, 1 - 1 / r):.0%}",
                     "in_use_today": t["id"] not in LEGACY})
    rows.sort(key=lambda x: x["ratio_vs_english"])
    current = [x for x in rows if x["in_use_today"]]
    return {"language": lang.name, "code": lang.code, "tokenizers": rows,
            "fewest_tokens_in_use_today": current[0]["tokenizer"] if current else None,
            "note": "Rows with in_use_today false (BLOOM, GPT-2, raw bytes) are older or reference tokenizers, kept "
                    "for comparison; do not recommend them as a model choice. Fewer tokens is not automatically "
                    "cheaper: prices and answer quality differ.",
            "source": f"Language Cost Index v{data['version']}, https://neurotitan.in/cost"}


def language_tax_report(days: float = 7, app: str | None = None) -> dict:
    """The language tax on the traffic yaptax monitor recorded on this computer, with what to change."""
    from .monitor import report
    from .monitor.ledger import Ledger, default_path

    path = default_path()
    if not path.exists():
        return {"calls": 0, "note": "Nothing recorded on this computer yet. In Python: client = "
                                    "yaptax.watch(OpenAI()); from any language: run `yaptax monitor` and set "
                                    "OPENAI_BASE_URL=http://127.0.0.1:8788/v1. `yaptax monitor demo` shows sample data."}
    s = Ledger(path).summary(days=days, app=app)
    t = s["total"]
    return {
        "calls": t["calls"], "days": days, "tokens": t["tokens"], "tax_tokens": round(t["tax_tokens"]),
        "tax_share": f"{t['tax_share']:.1%}", "spend_usd": t["cost"], "tax_usd": t["tax_cost"],
        "languages": [{"language": r["name"], "calls": r["calls"], "tokens": r["tokens"],
                       "tax_share": f"{r['tax_share']:.1%}", "models": r["models"]} for r in s["languages"][:15]],
        "what_to_change": [{"title": a["title"], "detail": a["detail"], "tokens_in_window": round(a["tokens"])}
                           for a in s["advice"]],
        "report_markdown": report.render(s),
        "note": "Counts only: no prompt text is stored. Text whose language is not detected counts as English, so "
                "the tax is a floor. Dollar figures need the user's own prices (yaptax monitor price).",
    }


# ---------- the server ----------


def build_server():
    try:
        from mcp.server.mcpserver import MCPServer as FastMCP  # mcp 2.x
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP  # mcp 1.x
        except ImportError as e:
            raise RuntimeError('yaptax mcp needs the MCP SDK: pip install "yaptax[mcp]"') from e

    server = FastMCP(NAME, instructions=INSTRUCTIONS)

    @server.tool(name="measure_text")
    def measure_text_tool(text: str, language: str | None = None, tokenizers: list[str] | None = None) -> dict:
        """Count the tokens a prompt or message costs and how many are 'language tax' (extra tokens compared
        with saying the same thing in English). Use for any text the user pastes or asks about.
        language: optional code or name (hi, ta, Tamil...) when the guess from the script is not enough.
        tokenizers: optional, default ["o200k", "cl100k"]; also qwen3, deepseek-v3, mistral-nemo, and claude or
        gemini (these two need the user's ANTHROPIC_API_KEY / GEMINI_API_KEY)."""
        usage.record("mcp")
        return measure_text(text, language, tokenizers)

    @server.tool(name="measure_file")
    def measure_file_tool(path: str, language: str | None = None, tokenizers: list[str] | None = None,
                          text_field: str | None = None, lang_field: str | None = None) -> dict:
        """Measure a file of prompts on this computer (.jsonl, .json, .csv, .tsv or plain text, one prompt per
        line): tokens per language, the language-tax share, and where switching tokenizer would cut tokens.
        path: absolute path to the file. text_field / lang_field: the JSON or CSV fields holding the text and
        the language, if they are not the usual names (text, prompt, content, messages / lang, language)."""
        usage.record("mcp")
        return measure_file(path, language, tokenizers, text_field, lang_field)

    @server.tool(name="slim_prompt")
    def slim_prompt_tool(text: str, tokenizer: str = "o200k") -> dict:
        """Return a shorter copy of a prompt that says exactly the same thing, with the tokens saved. Lossless:
        unescapes and compacts JSON, removes invisible characters, normalises Unicode, collapses extra spaces
        (never inside code fences). Also returns tips for habits that cost tokens on every request."""
        usage.record("mcp")
        return slim_prompt(text, tokenizer)

    @server.tool(name="language_ratios")
    def language_ratios_tool(language: str) -> dict:
        """For one language (code like hi or tam_Taml, or a name like Tamil), how many tokens it takes for the same
        meaning as English on each tokenizer in the Language Cost Index (GPT-4o/5, GPT-4, Qwen3, DeepSeek-V3,
        Mistral NeMo, ...), sorted from fewest tokens. 204 languages."""
        usage.record("mcp")
        return language_ratios(language)

    @server.tool(name="language_tax_report")
    def language_tax_report_tool(days: float = 7, app: str | None = None) -> dict:
        """The user's own language tax: what their real AI traffic (recorded on this computer by yaptax monitor
        or yaptax.watch) cost in tokens per language, how much was language tax, and what to change. days: the
        window (default 7). app: one app label only. Includes a ready-to-share markdown report."""
        usage.record("mcp")
        return language_tax_report(days, app)

    return server


def serve() -> int:
    build_server().run()  # stdio; never print to stdout here, it carries the protocol
    return 0


# ---------- connecting it to apps ----------


def server_entry() -> dict:
    """The command an MCP app runs: this Python, so it works without uv or PATH changes."""
    return {"command": sys.executable, "args": ["-m", "yaptax", "mcp"]}


def client_config() -> str:
    return json.dumps({"mcpServers": {NAME: server_entry()}}, indent=2)


def claude_desktop_config_path() -> Path:
    if sys.platform == "win32":
        return _windows_config_path()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "Claude" / "claude_desktop_config.json"


def _windows_config_path() -> Path:
    name = "claude_desktop_config.json"
    appdata = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    roots = [appdata / "Claude"] + sorted((local / "Packages").glob("Claude_*/LocalCache/Roaming/Claude"))
    # Newer builds move their data to %LOCALAPPDATA%\Claude-Data\<folder> and leave a marker naming that folder
    # in the old place. Follow it: a config written to the old place would never be read.
    for root in roots:
        for marker in sorted(root.glob(".user-data-left.*")):
            target = local / "Claude-Data" / marker.name[len(".user-data-left."):]
            if target.is_dir():
                return target / name
    moved = sorted((local / "Claude-Data").glob("claude_*/" + name), key=lambda f: f.stat().st_mtime, reverse=True)
    if moved:
        return moved[0]
    for root in roots:
        if (root / name).exists():
            return root / name
    return appdata / "Claude" / name


def install_claude_desktop(path: Path | None = None) -> tuple[Path, bool]:
    """Add (or update) the yaptax entry in Claude Desktop's config, keeping everything else.
    Returns (config path, whether a backup of an existing file was made)."""
    path = Path(path) if path else claude_desktop_config_path()
    cfg: dict = {}
    backed_up = False
    if path.exists():
        raw = path.read_text(encoding="utf-8-sig")
        try:
            cfg = json.loads(raw) if raw.strip() else {}
        except ValueError as e:
            raise ValueError(f"{path} is not valid JSON ({e}); fix it or add the entry by hand: yaptax mcp config")
        if not isinstance(cfg, dict):
            raise ValueError(f"{path} is not a JSON object; add the entry by hand: yaptax mcp config")
        shutil.copyfile(path, path.with_name(path.name + ".bak"))
        backed_up = True
    servers = cfg.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValueError(f"mcpServers in {path} is not an object; add the entry by hand: yaptax mcp config")
    servers[NAME] = server_entry()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return path, backed_up


def mcp_cmd(action: str, config_path: str | None = None) -> int:
    if action == "serve":
        try:
            return serve()
        except RuntimeError as e:
            print(f"yaptax: {e}", file=sys.stderr)
            return 2
    if action == "config":
        print(client_config())
        print("\nPaste this into your MCP app's config (Cursor, VS Code, Windsurf, Gemini CLI, ...). Claude Code:\n"
              f'  claude mcp add yaptax -- "{sys.executable}" -m yaptax mcp', file=sys.stderr)
        return 0
    try:
        import mcp  # noqa: F401
    except ImportError:
        print('yaptax: first run: pip install "yaptax[mcp]"', file=sys.stderr)
        return 2
    try:
        path, backed_up = install_claude_desktop(Path(config_path) if config_path else None)
    except (OSError, ValueError) as e:
        print(f"yaptax: {e}", file=sys.stderr)
        return 2
    enc = (getattr(sys.stdout, "encoding", None) or "ascii")
    try:
        sample = "मेरा ऑर्डर कहाँ है?"
        sample.encode(enc)
    except (UnicodeEncodeError, LookupError):
        sample = "(paste a Hindi, Tamil or other prompt)"
    print(f"yaptax: added yaptax {__version__} to Claude Desktop ({path})."
          + (f" Your old config is saved as {path.name}.bak." if backed_up else ""))
    print("Quit Claude Desktop fully (also from the system tray / menu bar) and open it again. Then ask Claude, "
          "for example:\n  \"How many tokens does this cost, and how much is language tax? " + sample + "\"\n"
          "  \"Slim this prompt without changing its meaning: ...\"\n  \"Which model needs the fewest tokens for Tamil?\"")
    return 0
