"""The monitor's local ledger: one row of counts per AI call, in SQLite on this machine.

Recording happens on a background thread, so watching a client adds no latency to the call itself: the caller
hands over the request's text and the provider's usage numbers, and the worker counts, scores and stores them.
No prompt or answer text is ever written.
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

from .. import index, usage
from . import measure

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    source TEXT NOT NULL,           -- sdk or proxy
    app TEXT NOT NULL,              -- your label for the product or feature
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    tokenizer TEXT NOT NULL,
    basis TEXT NOT NULL,            -- index or approx
    lang TEXT NOT NULL,
    lang_source TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    reasoning_tokens INTEGER NOT NULL,
    cached_tokens INTEGER NOT NULL,
    eng_prompt REAL NOT NULL,       -- the prompt's tokens if the same meaning were in English
    eng_completion REAL NOT NULL,
    slim_tokens REAL NOT NULL,      -- prompt tokens `yaptax slim` would remove
    template TEXT NOT NULL,         -- fingerprint of the system prompt (never the text)
    template_lang TEXT NOT NULL,
    template_tokens INTEGER NOT NULL,
    usage_reported INTEGER NOT NULL,
    streamed INTEGER NOT NULL,
    latency_ms INTEGER NOT NULL,
    status INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS calls_ts ON calls (ts);
"""


def config_dir() -> Path:
    return usage._config_path().parent


def default_path() -> Path:
    return Path(os.environ.get("YAPTAX_LEDGER") or config_dir() / "ledger.db")


# ---------------------------------------------------------------- prices (the user's own, never shipped)

def prices_path() -> Path:
    return Path(os.environ.get("YAPTAX_PRICES") or config_dir() / "prices.json")


def load_prices(path: Path | None = None) -> dict[str, tuple[float, float]]:
    try:
        raw = json.loads((path or prices_path()).read_text(encoding="utf-8"))
        return {k.lower(): (float(v["input"]), float(v["output"])) for k, v in raw.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def set_price(model: str, input_per_million: float, output_per_million: float, path: Path | None = None) -> Path:
    if input_per_million < 0 or output_per_million < 0:
        raise ValueError("prices are USD per 1M tokens and cannot be negative")
    p = path or prices_path()
    cur = {k: {"input": i, "output": o} for k, (i, o) in load_prices(p).items()}
    cur[model.lower()] = {"input": input_per_million, "output": output_per_million}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cur, indent=2, sort_keys=True), encoding="utf-8")
    return p


def price_for(model: str, prices: dict[str, tuple[float, float]]) -> tuple[float, float] | None:
    """Exact name first, then the longest configured prefix (gpt-4o matches gpt-4o-2024-08-06)."""
    names = [(model or "").lower(), (model or "").lower().rsplit("/", 1)[-1]]
    for n in names:
        if n in prices:
            return prices[n]
    best = None
    for k in prices:
        if any(n.startswith(k) for n in names) and (best is None or len(k) > len(best)):
            best = k
    return prices[best] if best else None


# ---------------------------------------------------------------- the ledger

class Ledger:
    def __init__(self, path: str | Path | None = None):
        self.path = str(path or default_path())
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, timeout=10)
        if self.path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._q: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._atexit = False

    # -- writing

    def submit(self, **job) -> None:
        """Queue one call for scoring and storing; returns at once. See `score` for the fields."""
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._run, name="yaptax-ledger", daemon=True)
            self._worker.start()
            if not self._atexit:
                atexit.register(self.flush)
                self._atexit = True
        job.setdefault("ts", time.time())  # when the call happened, not when it was scored
        self._q.put(job)

    def _run(self) -> None:
        while True:
            job = self._q.get()
            try:
                self.write(score(**job))
            except Exception:  # never let accounting break the caller's program
                pass
            finally:
                self._q.task_done()

    def flush(self, timeout: float = 5.0) -> None:
        """Wait (up to timeout seconds) until every queued call is stored."""
        end = time.time() + timeout
        while self._q.unfinished_tasks and time.time() < end:
            time.sleep(0.01)

    def write(self, row: dict) -> None:
        cols = ", ".join(row)
        qs = ", ".join("?" for _ in row)
        with self._lock:
            self._db.execute(f"INSERT INTO calls ({cols}) VALUES ({qs})", tuple(row.values()))
            self._db.commit()

    def clear(self) -> int:
        with self._lock:
            n = self._db.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
            self._db.execute("DELETE FROM calls")
            self._db.commit()
        return n

    def import_rows(self, rows) -> int:
        """Add rows exported from another ledger (counts only). Unknown keys are ignored; returns rows added."""
        n = 0
        with self._lock:
            for r in rows:
                row = {k: r[k] for k in COLUMNS if k in r}
                if set(row) != set(COLUMNS):
                    continue
                self._db.execute(f"INSERT INTO calls ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
                                 tuple(row.values()))
                n += 1
            self._db.commit()
        return n

    def export(self, path: str | Path, since: float = 0.0) -> int:
        """Write every row since `since` to a JSON Lines file of counts (no text), for combining elsewhere."""
        rows = self.rows(since)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: r[k] for k in COLUMNS}) + "\n")
        return len(rows)

    # -- reading

    def rows(self, since: float = 0.0, app: str | None = None) -> list[dict]:
        sql = "SELECT * FROM calls WHERE ts >= ?"
        args: list = [since]
        if app:
            sql += " AND app = ?"
            args.append(app)
        with self._lock:
            self._db.row_factory = sqlite3.Row
            out = [dict(r) for r in self._db.execute(sql + " ORDER BY ts", args).fetchall()]
            self._db.row_factory = None
        return out

    def summary(self, days: float = 7, app: str | None = None, prices: dict | None = None,
                now: float | None = None) -> dict:
        now = now or time.time()
        return summarise(self.rows(now - days * 86400, app), days, prices if prices is not None else load_prices(),
                         now, app)


COLUMNS = ("ts", "source", "app", "provider", "model", "tokenizer", "basis", "lang", "lang_source",
           "prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens", "eng_prompt",
           "eng_completion", "slim_tokens", "template", "template_lang", "template_tokens", "usage_reported",
           "streamed", "latency_ms", "status")


def combine(paths) -> Ledger:
    """One in-memory ledger from several ledger files (.db) and/or exports (.jsonl), e.g. one per server."""
    led = Ledger(":memory:")
    for p in paths:
        p = Path(p)
        if not p.exists():
            raise FileNotFoundError(f"no such ledger or export: {p}")
        if p.suffix.lower() in (".jsonl", ".json", ".ndjson"):
            with open(p, encoding="utf-8") as f:
                led.import_rows(json.loads(line) for line in f if line.strip())
        else:
            led.import_rows(Ledger(p).rows(0))
    return led


def score(*, source: str, provider: str, model: str, pairs: list, usage_numbers: dict | None, answer: str = "",
          hint: str | None = None, app: str = "", streamed: bool = False, latency_ms: int = 0, status: int = 200,
          ts: float | None = None) -> dict:
    """One ledger row from a call. usage_numbers: prompt, completion, reasoning, cached (any may be missing);
    when the provider reported none we count the text ourselves on the model's tokenizer."""
    req = measure.analyse_request(pairs, model, hint)
    u = usage_numbers or {}
    reported = "prompt" in u and "completion" in u
    if status >= 400:
        p = c = r = cached = 0
    elif reported:
        p, c = int(u["prompt"] or 0), int(u["completion"] or 0)
        r, cached = int(u.get("reasoning") or 0), int(u.get("cached") or 0)
    else:
        count = _counter(req.tokenizer)
        p = int(u.get("prompt") or sum(count(t) for _, t in pairs))
        c = int(u.get("completion") or (count(answer) if answer else 0))
        r, cached = int(u.get("reasoning") or 0), int(u.get("cached") or 0)
    r = min(r, c)
    visible = c - r
    eng_c = r + visible * measure.answer_english_share(answer, req.tokenizer, req)
    return {
        "ts": ts or time.time(), "source": source, "app": app or "", "provider": provider, "model": model or "?",
        "tokenizer": req.tokenizer, "basis": req.basis, "lang": req.lang, "lang_source": req.lang_source,
        "prompt_tokens": p, "completion_tokens": c, "reasoning_tokens": r, "cached_tokens": cached,
        "eng_prompt": p * req.english_share, "eng_completion": eng_c, "slim_tokens": p * req.slim_share,
        "template": req.template, "template_lang": req.template_lang, "template_tokens": req.template_tokens,
        "usage_reported": int(reported), "streamed": int(streamed), "latency_ms": int(latency_ms),
        "status": int(status),
    }


def _counter(tok: str):
    from .. import tokenizers
    try:
        return tokenizers.counter(tok)
    except Exception:
        return tokenizers.counter("o200k")


# ---------------------------------------------------------------- summary

def _money(rows: list[dict], prices: dict) -> tuple[float | None, float | None, int]:
    """(cost, tax cost, calls priced) for rows; None when no row has a price."""
    cost = tax = 0.0
    priced = 0
    for r in rows:
        pr = price_for(r["model"], prices)
        if not pr:
            continue
        i, o = pr
        priced += 1
        cost += (r["prompt_tokens"] * i + r["completion_tokens"] * o) / 1e6
        tax += ((r["prompt_tokens"] - r["eng_prompt"]) * i + (r["completion_tokens"] - r["eng_completion"]) * o) / 1e6
    return (cost, tax, priced) if priced else (None, None, 0)


def _agg(rows: list[dict], prices: dict) -> dict:
    tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows)
    english = sum(r["eng_prompt"] + r["eng_completion"] for r in rows)
    cost, tax_cost, priced = _money(rows, prices)
    return {
        "calls": len(rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "tokens": tokens,
        "english_tokens": english,
        "tax_tokens": max(0.0, tokens - english),
        "tax_share": max(0.0, 1 - english / tokens) if tokens else 0.0,
        "slim_tokens": sum(r["slim_tokens"] for r in rows),
        "cached_tokens": sum(r["cached_tokens"] for r in rows),
        "cost": cost,
        "tax_cost": tax_cost,
        "priced_calls": priced,
    }


def _group(rows: list[dict], key) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


def summarise(rows: list[dict], days: float, prices: dict, now: float, app: str | None = None) -> dict:
    from . import advice

    names = {c: l.name for c, l in index.languages().items()}
    names["unknown"] = "Not detected"
    ok = [r for r in rows if r["status"] < 400]
    total = _agg(ok, prices)
    span_days = (ok[-1]["ts"] - ok[0]["ts"]) / 86400 if len(ok) > 1 else 0.0
    window = min(days, max(span_days, 0.0))
    # Monthly figures only once there is at least a day of traffic; less would be a guess.
    month = 30 / window if window >= 1 else None

    langs = []
    for code, rs in _group(ok, lambda r: r["lang"]).items():
        a = _agg(rs, prices)
        a.update(lang=code, name=names.get(code, code),
                 models=sorted({r["model"] for r in rs}),
                 tokenizers=sorted({r["tokenizer"] for r in rs}),
                 by_tokenizer={t: sum(r["prompt_tokens"] + r["completion_tokens"] for r in g)
                               for t, g in _group([r for r in rs if r["basis"] == "index"],
                                                  lambda r: r["tokenizer"]).items()},
                 approx=any(r["basis"] == "approx" for r in rs),
                 approx_share=sum(r["basis"] == "approx" for r in rs) / len(rs))
        langs.append(a)
    langs.sort(key=lambda a: (-a["tax_tokens"], -a["calls"]))

    models = []
    for m, rs in _group(ok, lambda r: r["model"]).items():
        a = _agg(rs, prices)
        a.update(model=m, tokenizer=rs[0]["tokenizer"], basis=rs[0]["basis"], provider=rs[0]["provider"],
                 price=price_for(m, prices))
        models.append(a)
    models.sort(key=lambda a: -a["tokens"])

    apps = []
    for name, rs in _group(ok, lambda r: r["app"] or "(no label)").items():
        a = _agg(rs, prices)
        a["app"] = name
        apps.append(a)
    apps.sort(key=lambda a: -a["tokens"])

    templates = []
    for fp, rs in _group([r for r in ok if r["template"]], lambda r: r["template"]).items():
        # The ledger keeps o200k counts. Show what the models that received the prompt were sent, using the
        # Index ratios, averaged over the sends when the same prompt went to more than one tokenizer.
        n_o, t_lang = rs[0]["template_tokens"], rs[0]["template_lang"]
        english = n_o / measure.ratio(t_lang, "o200k")
        templates.append({
            "template": fp, "sends": len(rs), "lang": rs[0]["template_lang"],
            "name": names.get(rs[0]["template_lang"], rs[0]["template_lang"] or "?"),
            "tokens": round(english * sum(measure.ratio(t_lang, r["tokenizer"]) for r in rs) / len(rs)),
            "english_tokens": english, "cached_tokens": sum(r["cached_tokens"] for r in rs),
            "prompt_tokens": sum(r["prompt_tokens"] for r in rs),
            "models": sorted({r["model"] for r in rs}),
            "providers": sorted({r["provider"] for r in rs}),
            "tokenizers": sorted({r["tokenizer"] for r in rs}),
        })
    templates.sort(key=lambda t: -(t["tokens"] * t["sends"]))

    by_day = []
    for d, rs in sorted(_group(ok, lambda r: datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d")).items()):
        a = _agg(rs, prices)
        by_day.append({"day": d, "calls": a["calls"], "tokens": a["tokens"], "english_tokens": a["english_tokens"],
                       "tax_tokens": a["tax_tokens"]})

    s = {
        "generated": now,
        "days": days,
        "app": app,
        "since": now - days * 86400,
        "first_call": ok[0]["ts"] if ok else None,
        "last_call": ok[-1]["ts"] if ok else None,
        "span_days": span_days,
        "month_factor": month,
        "failed": len(rows) - len(ok),
        "unknown_share": (sum(1 for r in ok if r["lang"] == "unknown") / len(ok)) if ok else 0.0,
        "approx_share": (sum(1 for r in ok if r["basis"] == "approx") / len(ok)) if ok else 0.0,
        "estimated_usage_share": (sum(1 for r in ok if not r["usage_reported"]) / len(ok)) if ok else 0.0,
        "total": total,
        "languages": langs,
        "models": models,
        "apps": apps,
        "templates": templates[:20],
        "by_day": by_day,
        "prices_set": bool(prices),
    }
    s["advice"] = advice.build(s)
    return s
