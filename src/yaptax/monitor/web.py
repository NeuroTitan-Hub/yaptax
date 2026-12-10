"""The monitor's dashboard and JSON, served either by the proxy (FastAPI) or, without the router extra, by the
standard library's HTTP server. Both bind to 127.0.0.1 by default: the numbers stay on this machine.

With an access token (--token, or generated automatically when listening beyond this machine), every route but
/health needs it: open the dashboard once as /?token=..., which sets a cookie, or send the header x-yaptax-token.
"""

from __future__ import annotations

import hmac
import json
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlparse

from .. import __version__
from . import report

COOKIE = "yaptax_token"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def dashboard_html() -> str:
    return resources.files("yaptax.monitor").joinpath("dashboard.html").read_text(encoding="utf-8")


def _days(q: dict) -> float:
    try:
        d = float(q.get("days", 7))
    except (TypeError, ValueError):
        d = 7.0
    return min(max(d, 1 / 24), 3650)


def handle(path: str, q: dict, ledger, proxy: dict | None = None,
           extra: dict | None = None) -> tuple[int, str, bytes]:
    """(status, content type, body) for the dashboard's GET routes, with no access check."""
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


def presented_token(q: dict, headers: dict) -> str:
    """The token a request carries: ?token=, the x-yaptax-token header, or the dashboard cookie."""
    if q.get("token"):
        return q["token"]
    h = {k.lower(): v for k, v in headers.items()}
    if h.get("x-yaptax-token"):
        return h["x-yaptax-token"]
    c = SimpleCookie()
    try:
        c.load(h.get("cookie", ""))
    except Exception:
        return ""
    return c[COOKIE].value if COOKIE in c else ""


def token_ok(token: str | None, presented: str) -> bool:
    return not token or (bool(presented) and hmac.compare_digest(token.encode(), presented.encode()))


DENIED_HTML = b"""<!doctype html><meta charset="utf-8"><title>yaptax monitor</title>
<body style="font:15px/1.5 system-ui,sans-serif;max-width:560px;margin:80px auto;color:#111">
<h1 style="font-size:18px">This dashboard needs its access token</h1>
<p>Open it once as <code>/?token=YOUR_TOKEN</code>. The token was printed when <code>yaptax monitor</code>
started, or set with <code>--token</code>.</p></body>"""


def respond(path: str, q: dict, headers: dict, ledger, token: str | None = None, proxy: dict | None = None,
            extra: dict | None = None) -> tuple[int, str, bytes, dict]:
    """handle() behind the access check: (status, content type, body, extra response headers)."""
    if path != "/health" and not token_ok(token, presented_token(q, headers)):
        if path in ("/", "/index.html"):
            return 401, "text/html; charset=utf-8", DENIED_HTML, {}
        return 401, "application/json", b'{"error": "access token required (x-yaptax-token)"}', {}
    if token and q.get("token") and path in ("/", "/index.html"):
        cookie = f"{COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=2592000"
        return 303, "text/plain", b"", {"Location": "/", "Set-Cookie": cookie}
    status, ctype, body = handle(path, q, ledger, proxy, extra)
    return status, ctype, body, {}


def serve(ledger, host: str = "127.0.0.1", port: int = 8788, extra: dict | None = None,
          token: str | None = None) -> None:
    """Dashboard only (no proxy), with nothing but the standard library."""

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(u.query).items()}
            status, ctype, body, more = respond(u.path, q, dict(self.headers.items()), ledger, token, extra=extra)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in more.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    ThreadingHTTPServer((host, port), H).serve_forever()
