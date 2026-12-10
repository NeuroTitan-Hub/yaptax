"""Opt-in, anonymous usage counts.

Off unless you turn it on (`yaptax telemetry on`, or answer "y" to the one-time question in an interactive
terminal). When on, each command sends one small message: a random install id made on your machine, the
command name (measure, check, ...), the yaptax version, the OS family and the Python version. Never your
text, file names, token counts, keys or anything else. The server keeps one row per install, day and command.

    yaptax telemetry status | on | off
    YAPTAX_TELEMETRY=0 (or DO_NOT_TRACK=1) turns it off for one run or a whole machine; YAPTAX_TELEMETRY=1 on.

Why: to know whether people come back to yaptax after the first try, so we know what to improve.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import threading
import uuid
from pathlib import Path

from . import __version__

ENDPOINT = "https://migswpcyqacltkcdridr.supabase.co/rest/v1/rpc/yaptax_ping"
# A publishable key: it can only call yaptax_ping (insert one counted row); it cannot read anything.
PUBLISHABLE_KEY = "sb_publishable_KE5rSelCyisvCyttY1JcZQ_8krck1IS"
COMMANDS = {"measure", "check", "ratios", "router", "demo", "quality", "slim", "providers", "tokens",
            "mcp", "skill", "monitor"}
CI_VARS = ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "JENKINS_URL", "TF_BUILD", "PYTEST_CURRENT_TEST")

_pending: list[threading.Thread] = []


def _config_path() -> Path:
    base = os.environ.get("YAPTAX_CONFIG_DIR")
    if base:
        return Path(base) / "usage.json"
    if sys.platform == "win32":
        root = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "yaptax" / "usage.json"


def _read() -> dict:
    try:
        return json.loads(_config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write(state: dict) -> None:
    p = _config_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except OSError:
        pass


def _env_choice() -> bool | None:
    if os.environ.get("DO_NOT_TRACK", "").strip() not in ("", "0"):
        return False
    v = os.environ.get("YAPTAX_TELEMETRY", "").strip().lower()
    if v in ("0", "off", "false", "no"):
        return False
    if v in ("1", "on", "true", "yes"):
        return True
    return None


def enabled() -> bool:
    env = _env_choice()
    if env is not None:
        return env
    return bool(_read().get("enabled"))


def set_enabled(on: bool) -> dict:
    state = _read()
    state["enabled"] = on
    state["asked"] = True
    if on and not state.get("install_id"):
        state["install_id"] = str(uuid.uuid4())
    if not on:
        state.pop("install_id", None)  # a later opt-in starts as a new, unlinked install
    _write(state)
    return state


def status_text() -> str:
    env = _env_choice()
    on = enabled()
    lines = [f"Anonymous usage counts: {'on' if on else 'off'}"
             + (" (set by YAPTAX_TELEMETRY or DO_NOT_TRACK)" if env is not None else "")]
    lines.append(f"Settings file: {_config_path()}")
    lines.append("Sent when on: a random install id, the command name, the yaptax version, OS family, Python version.")
    lines.append("Never sent: your text, file names, token counts, keys. Turn off: yaptax telemetry off")
    return "\n".join(lines)


def _interactive() -> bool:
    if any(os.environ.get(v) for v in CI_VARS):
        return False
    try:
        return sys.stdin.isatty() and sys.stderr.isatty()
    except (AttributeError, ValueError):
        return False


def maybe_ask() -> None:
    """Ask once, in an interactive terminal only. The default answer is no."""
    if _env_choice() is not None or _read().get("asked") or not _interactive():
        return
    print("\nyaptax: help us see whether people come back to yaptax? This sends anonymous usage counts\n"
          "(a random id, the command name, version, OS). Never your text, files or keys. You can change it\n"
          "any time with `yaptax telemetry on|off`.", file=sys.stderr)
    try:
        answer = input("Share anonymous usage counts? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = ""
    set_enabled(answer in ("y", "yes"))
    print("yaptax: thank you, usage counts are on.\n" if answer in ("y", "yes")
          else "yaptax: OK, nothing will be sent.\n", file=sys.stderr)


def payload(command: str) -> dict | None:
    state = _read()
    install = state.get("install_id")
    if not install:
        if _env_choice() is not True:
            return None
        state = set_enabled(True)  # YAPTAX_TELEMETRY=1 without a saved id: make one
        install = state["install_id"]
    return {
        "p_install": install,
        "p_command": command,
        "p_version": __version__[:20],
        "p_os": {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux" if sys.platform.startswith("linux")
                                                            else "other"),
        "p_py": platform.python_version().rsplit(".", 1)[0][:8],
    }


def _send(body: dict) -> None:
    try:
        import urllib.request

        req = urllib.request.Request(
            ENDPOINT, data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json", "apikey": PUBLISHABLE_KEY,
                     "User-Agent": f"yaptax/{__version__}"})
        urllib.request.urlopen(req, timeout=3).close()
    except Exception:  # never let counting break or slow the tool
        pass


def record(command: str) -> None:
    """Count one use of a command, in the background, if the user opted in."""
    if command not in COMMANDS or not enabled():
        return
    body = payload(command)
    if body is None:
        return
    t = threading.Thread(target=_send, args=(body,), daemon=True)
    t.start()
    _pending.append(t)


def flush(timeout: float = 1.5) -> None:
    """Wait briefly for counts in flight, so a short command doesn't exit before its count is sent."""
    for t in _pending:
        t.join(timeout)
    _pending.clear()
