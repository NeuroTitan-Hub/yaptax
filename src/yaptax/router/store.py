"""A small SQLite log of routed requests, and the totals the dashboard shows.

Privacy: no prompt or answer text is stored, only language, models, token counts, costs and timing.
"""

from __future__ import annotations

import secrets
import sqlite3
import threading
import time
from pathlib import Path

from .. import index

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    lang TEXT NOT NULL,
    lang_source TEXT NOT NULL,
    model TEXT NOT NULL,
    baseline TEXT NOT NULL,
    pinned INTEGER NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    usage_reported INTEGER NOT NULL,
    cost REAL NOT NULL,
    baseline_cost REAL NOT NULL,
    saved REAL NOT NULL,
    latency_ms INTEGER NOT NULL,
    status INTEGER NOT NULL,
    fell_back INTEGER NOT NULL
);
"""

# Autopilot (see autopilot.py). `unit` is a salted hash of a conversation: it keeps conversations apart on this
# machine and is never exported.
AP_SCHEMA = """
CREATE TABLE IF NOT EXISTS ap_meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ap_units (
    unit TEXT NOT NULL, epoch TEXT NOT NULL, lang TEXT NOT NULL, arm TEXT NOT NULL, model TEXT NOT NULL,
    ts REAL NOT NULL, last REAL NOT NULL, x REAL NOT NULL, y REAL NOT NULL, requests INTEGER NOT NULL,
    checked INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (unit, epoch)
);
CREATE TABLE IF NOT EXISTS ap_est (
    lang TEXT NOT NULL, model TEXT NOT NULL, n INTEGER NOT NULL, cost REAL NOT NULL, PRIMARY KEY (lang, model)
);
CREATE TABLE IF NOT EXISTS ap_checks (
    lang TEXT NOT NULL, model TEXT NOT NULL, epoch TEXT NOT NULL,
    judged INTEGER NOT NULL, good INTEGER NOT NULL, dropped INTEGER NOT NULL,
    base_cost REAL NOT NULL, cand_cost REAL NOT NULL, check_cost REAL NOT NULL,
    PRIMARY KEY (lang, model, epoch)
);
CREATE TABLE IF NOT EXISTS ap_halts (lang TEXT NOT NULL, model TEXT NOT NULL, ts REAL NOT NULL,
    PRIMARY KEY (lang, model));
"""


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        # Write-ahead log: a request no longer waits for the disk. A power cut can lose the last few rows of the log.
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        self._db.executescript(SCHEMA + AP_SCHEMA)
        # running totals, so that deciding on a check never has to add up the whole table
        self._ap_spent = self._db.execute("SELECT COALESCE(SUM(y), 0) FROM ap_units").fetchone()[0]
        self._ap_checks = self._db.execute("SELECT COALESCE(SUM(check_cost), 0) FROM ap_checks").fetchone()[0]

    def record(self, **row) -> None:
        row.setdefault("ts", time.time())
        cols = ", ".join(row)
        qs = ", ".join("?" for _ in row)
        with self._lock:
            self._db.execute(f"INSERT INTO requests ({cols}) VALUES ({qs})", tuple(row.values()))
            self._db.commit()

    def _rows(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            self._db.row_factory = sqlite3.Row
            return self._db.execute(sql, args).fetchall()

    def summary(self) -> dict:
        names = {c: l.name for c, l in index.languages().items()}
        ok = "status < 400"
        t = self._rows(f"SELECT COUNT(*) n, COALESCE(SUM(cost),0) c, COALESCE(SUM(baseline_cost),0) b, "
                       f"COALESCE(SUM(saved),0) s, COALESCE(SUM(usage_reported),0) u FROM requests WHERE {ok}")[0]
        failed = self._rows(f"SELECT COUNT(*) n FROM requests WHERE NOT ({ok})")[0]["n"]
        langs = []
        for r in self._rows(f"SELECT lang, COUNT(*) n, SUM(cost) c, SUM(baseline_cost) b, SUM(saved) s, "
                            f"SUM(prompt_tokens + completion_tokens) tok FROM requests WHERE {ok} "
                            f"GROUP BY lang ORDER BY s DESC, n DESC"):
            models = {m["model"]: m["n"] for m in self._rows(
                f"SELECT model, COUNT(*) n FROM requests WHERE {ok} AND lang = ? GROUP BY model ORDER BY n DESC", (r["lang"],))}
            langs.append({
                "lang": r["lang"],
                "name": names.get(r["lang"], "Unknown"),
                "requests": r["n"],
                "tokens": r["tok"],
                "cost": r["c"],
                "baseline_cost": r["b"],
                "saved": r["s"],
                "saved_pct": (r["s"] / r["b"]) if r["b"] else 0.0,
                "models": models,
            })
        models = [{"model": r["model"], "requests": r["n"], "cost": r["c"]} for r in self._rows(
            f"SELECT model, COUNT(*) n, SUM(cost) c FROM requests WHERE {ok} GROUP BY model ORDER BY n DESC")]
        recent = [dict(r) for r in self._rows(
            "SELECT ts, lang, model, baseline, prompt_tokens, completion_tokens, cost, baseline_cost, saved, "
            "latency_ms, status, fell_back FROM requests ORDER BY id DESC LIMIT 25")]
        for r in recent:
            r["name"] = names.get(r["lang"], "Unknown")
        return {
            "requests": t["n"],
            "failed": failed,
            "usage_reported": t["u"],
            "cost": t["c"],
            "baseline_cost": t["b"],
            "saved": t["s"],
            "saved_pct": (t["s"] / t["b"]) if t["b"] else 0.0,
            "languages": langs,
            "models": models,
            "recent": recent,
        }

    # --- autopilot ------------------------------------------------------------------------------------------

    def _write(self, *statements: tuple[str, tuple]) -> None:
        with self._lock:
            for sql, args in statements:
                self._db.execute(sql, args)
            self._db.commit()

    def ap_salt(self) -> str:
        self._write(("INSERT OR IGNORE INTO ap_meta VALUES ('salt', ?)", (secrets.token_hex(16),)))
        return self._rows("SELECT v FROM ap_meta WHERE k = 'salt'")[0]["v"]

    def ap_lang(self, unit: str) -> str | None:
        """The language this conversation was filed under when it began."""
        r = self._rows("SELECT lang FROM ap_units WHERE unit = ? ORDER BY ts LIMIT 1", (unit,))
        return r[0]["lang"] if r else None

    def ap_add(self, a, cost: float, estimates: dict[str, float]) -> None:
        now = time.time()
        self._ap_spent += cost
        self._write(
            ("INSERT INTO ap_units VALUES (?,?,?,?,?,?,?,?,?,1,0) ON CONFLICT (unit, epoch) DO UPDATE SET "
             "y = y + excluded.y, requests = requests + 1, last = excluded.last",
             (a.unit, a.epoch, a.lang, a.arm, a.model, now, now, a.expected, cost)),
            *(("INSERT INTO ap_est VALUES (?,?,1,?) ON CONFLICT (lang, model) DO UPDATE SET n = n + 1, "
               "cost = cost + excluded.cost", (a.lang, m, c)) for m, c in estimates.items()))

    def ap_claim_check(self, a) -> bool:
        """One check per conversation at most: several from the same chat are not independent evidence."""
        with self._lock:
            n = self._db.execute("UPDATE ap_units SET checked = 1 WHERE unit = ? AND epoch = ? AND checked = 0",
                                 (a.unit, a.epoch)).rowcount
            self._db.commit()
        return n == 1

    def ap_can_afford(self, share: float) -> bool:
        """Checks may cost at most this share of what the router has spent so far."""
        return self._ap_checks < share * self._ap_spent

    def ap_check(self, a, good: bool | None, base_cost: float, cand_cost: float, check_cost: float) -> None:
        judged = good is not None
        self._ap_checks += check_cost
        self._write(("INSERT INTO ap_checks VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT (lang, model, epoch) DO UPDATE SET "
                     "judged = judged + excluded.judged, good = good + excluded.good, "
                     "dropped = dropped + excluded.dropped, base_cost = base_cost + excluded.base_cost, "
                     "cand_cost = cand_cost + excluded.cand_cost, check_cost = check_cost + excluded.check_cost",
                     (a.lang, a.model, a.epoch, int(judged), int(bool(good)), int(not judged),
                      base_cost if judged else 0.0, cand_cost if judged else 0.0, check_cost)))

    def ap_tally(self, lang: str, model: str, epoch: str) -> tuple[int, int]:
        r = self._rows("SELECT judged, good FROM ap_checks WHERE lang = ? AND model = ? AND epoch = ?",
                       (lang, model, epoch))
        return (r[0]["judged"], r[0]["good"]) if r else (0, 0)

    def ap_halt(self, lang: str, model: str) -> None:
        self._write(("INSERT OR REPLACE INTO ap_halts VALUES (?,?,?)", (lang, model, time.time())))

    def ap_halts(self) -> dict[tuple[str, str], float]:
        return {(r["lang"], r["model"]): r["ts"] for r in self._rows("SELECT lang, model, ts FROM ap_halts")}

    def ap_export(self) -> dict:
        cells = [dict(r) for r in self._rows(
            "SELECT lang, model, epoch, arm, COUNT(*) n, SUM(requests) requests, SUM(y) y, SUM(y*y) yy, SUM(x) x, "
            "SUM(x*x) xx, SUM(x*y) xy FROM ap_units GROUP BY lang, model, epoch, arm ORDER BY lang, model, epoch, arm")]
        span = self._rows("SELECT MIN(ts) a, MAX(last) b FROM ap_units")[0]
        return {
            "first": span["a"], "last": span["b"], "cells": cells,
            "estimates": [dict(r) for r in self._rows("SELECT lang, model, n, cost FROM ap_est ORDER BY lang, model")],
            "checks": [dict(r) for r in self._rows("SELECT * FROM ap_checks ORDER BY lang, model, epoch")],
            "halts": [dict(r) for r in self._rows("SELECT lang, model, ts FROM ap_halts ORDER BY lang, model")],
        }
