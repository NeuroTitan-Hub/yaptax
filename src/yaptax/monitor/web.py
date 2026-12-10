"""The monitor's dashboard and JSON, served either by the proxy (FastAPI) or, without the router extra, by the
standard library's HTTP server. Both bind to 127.0.0.1 by default: the numbers stay on this machine."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlparse

from .. import __version__
from . import report
from .ledger import Ledger


def dashboard_html() -> str:
    return resources.files("yaptax.monitor").joinpath("dashboard.html").read_text(encoding="utf-8")


def _days(q: dict) -> float:
    try:
        d = float(q.get("days", 7))
    except (TypeError, ValueError):
        d = 7.0
    return min(max(d, 1 / 24), 3650)


def handle(path: str, q: dict, ledger: Ledger, proxy: dict | None = None,
           extra: dict | None = None) -> tuple[int, str, bytes]:
    """(status, content type, body) for the dashboard's GET routes."""
    if path in ("/", "/index.html"):
        return 200, "text/html; charset=utf-8", dashboard_html().encode("utf-8")
    if path == "/api/summary":
        s = ledger.summary(days=_days(q), app=q.get("app") or None)
        s["apps_all"] = sorted({r["app"] or "(no label)" for r in ledger.rows(0)}) if q.get("apps") else None
        s["proxy"] = proxy
        s["version"] = __version__
        s.update(extra or {})
        return 200, "application/json", json.dumps(s).encode("utf-8")
    if path == "/report.md":
        s = ledger.summary(days=_days(q), app=q.get("app") or None)
        return 200, "text/markdown; charset=utf-8", report.render(s).encode("utf-8")
    if path == "/health":
        return 200, "application/json", json.dumps({"ok": True, "version": __version__}).encode("utf-8")
    return 404, "application/json", b'{"error": "not found"}'


def serve(ledger: Ledger, host: str = "127.0.0.1", port: int = 8788, extra: dict | None = None) -> None:
    """Dashboard only (no proxy), with nothing but the standard library."""

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(u.query).items()}
            status, ctype, body = handle(u.path, q, ledger, extra=extra)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    ThreadingHTTPServer((host, port), H).serve_forever()
