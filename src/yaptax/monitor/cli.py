"""`yaptax monitor ...`: the command line for the monitor."""

from __future__ import annotations

import sys
import threading
import webbrowser
from pathlib import Path

from . import report
from .ledger import Ledger, load_prices, prices_path, set_price

USAGE = """yaptax monitor                       proxy and dashboard on http://127.0.0.1:8788 (needs yaptax[router])
yaptax monitor demo                  a week of sample traffic in the dashboard, in seconds
yaptax monitor report --days 7       the Language Tax Report (markdown) from your own traffic
yaptax monitor price gpt-4o 2.50 10  your price for a model, USD per 1M input and output tokens
yaptax monitor prices                the prices you have set
yaptax monitor clear --yes           delete every recorded call"""


def add_parser(sub) -> None:
    mo = sub.add_parser("monitor", help="measure the language tax on your real AI traffic (proxy, dashboard, "
                                        "report)", description=USAGE, formatter_class=_raw())
    mo.add_argument("action", nargs="?", default="serve",
                    choices=["serve", "demo", "report", "price", "prices", "clear"])
    mo.add_argument("values", nargs="*", help="for price: MODEL INPUT_PRICE OUTPUT_PRICE")
    mo.add_argument("--port", type=int, default=8788)
    mo.add_argument("--host", default="127.0.0.1",
                    help="address to listen on (default: %(default)s, this machine only)")
    mo.add_argument("--openai-upstream", default="https://api.openai.com/v1",
                    help="where /v1 requests go: any OpenAI-compatible API (default: %(default)s)")
    mo.add_argument("--anthropic-upstream", default="https://api.anthropic.com",
                    help="where /anthropic requests go (default: %(default)s)")
    mo.add_argument("--ledger", help="ledger file (default: in the yaptax settings folder; or YAPTAX_LEDGER)")
    mo.add_argument("--no-proxy", action="store_true", help="dashboard only")
    mo.add_argument("--open", action="store_true", help="open the dashboard in the browser")
    mo.add_argument("--days", type=float, default=7, help="report window in days (default: %(default)s)")
    mo.add_argument("--app", help="report on one app label only")
    mo.add_argument("--out", help="write the report to this file instead of printing it")
    mo.add_argument("--yes", action="store_true", help="confirm clear")


def _raw():
    import argparse

    return argparse.RawDescriptionHelpFormatter


def run(args) -> int:
    a = args.action
    if a == "price":
        if len(args.values) != 3:
            print("yaptax: usage: yaptax monitor price MODEL INPUT_PRICE OUTPUT_PRICE (USD per 1M tokens, from your "
                  "provider's pricing page)", file=sys.stderr)
            return 2
        try:
            p = set_price(args.values[0], float(args.values[1]), float(args.values[2]))
        except ValueError as e:
            print(f"yaptax: {e}", file=sys.stderr)
            return 2
        print(f"yaptax: {args.values[0]} = ${float(args.values[1]):g} in / ${float(args.values[2]):g} out per 1M "
              f"tokens (saved in {p}). Names match by prefix: 'gpt-4o' also prices 'gpt-4o-2024-08-06'.")
        return 0
    if a == "prices":
        prices = load_prices()
        if not prices:
            print("No prices set. Add one: yaptax monitor price MODEL INPUT OUTPUT (USD per 1M tokens).")
        for m, (i, o) in sorted(prices.items()):
            print(f"{m:<40} ${i:g} in  ${o:g} out  per 1M tokens")
        if prices:
            print(f"\n({prices_path()})")
        return 0

    if a == "demo":
        from . import demo

        led = demo.build()
        print(f"yaptax: wrote a week of sample traffic ({len(led.rows(0)):,} calls) to {demo.path()}. The messages "
              "are sample support messages written by NeuroTitan Labs, not real data.")
        return _serve(args, led, proxy=False, demo=True)

    led = Ledger(args.ledger) if args.ledger else Ledger()
    if a == "report":
        md = report.render(led.summary(days=args.days, app=args.app))
        if args.out:
            Path(args.out).write_text(md, encoding="utf-8")
            print(f"yaptax: wrote {args.out}", file=sys.stderr)
        else:
            print(md)
        return 0
    if a == "clear":
        if not args.yes:
            print(f"yaptax: this deletes every recorded call in {led.path}. Run again with --yes to confirm.",
                  file=sys.stderr)
            return 2
        print(f"yaptax: deleted {led.clear():,} calls from {led.path}")
        return 0
    return _serve(args, led, proxy=not args.no_proxy)


def _serve(args, led: Ledger, proxy: bool, demo: bool = False) -> int:
    url = f"http://{args.host}:{args.port}"
    if args.open or demo:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    if proxy:
        try:
            import uvicorn

            from .proxy import create_app
        except ImportError:
            print("yaptax: the proxy needs extra packages: pip install 'yaptax[router]'. Starting the dashboard "
                  "only; Python apps can still use yaptax.watch(client).", file=sys.stderr)
            proxy = False
    if proxy:
        print(f"yaptax monitor on {url}\n"
              f"  dashboard:  {url}/\n"
              f"  OpenAI:     OPENAI_BASE_URL={url}/v1      (forwards to {args.openai_upstream})\n"
              f"  Anthropic:  ANTHROPIC_BASE_URL={url}/anthropic\n"
              f"  Python:     client = yaptax.watch(OpenAI())   (no proxy needed)\n"
              f"Counts only: no prompt text is stored. Ledger: {led.path}")
        app = create_app(led, args.openai_upstream, args.anthropic_upstream)
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        return 0
    from . import web

    print(f"yaptax monitor dashboard on {url}/  (ledger: {led.path})" + ("  [demo data]" if demo else ""))
    try:
        web.serve(led, args.host, args.port, extra={"demo": True} if demo else None)
    except KeyboardInterrupt:
        pass
    return 0
