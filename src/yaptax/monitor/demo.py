"""`yaptax monitor demo`: a week of sample traffic in a separate demo ledger, so the dashboard can be seen in
seconds. The messages are the router demo's support messages, written by NeuroTitan Labs: not real customer
data. Token counts come from the same scoring code real traffic uses; no prices are set, so no dollar figures."""

from __future__ import annotations

import json
import random
import time
from importlib import resources

from .ledger import Ledger, config_dir, score

SYSTEM_EN = ("You are the support assistant for an online store. Answer in the customer's language, briefly and "
             "politely. If you need an order number, ask for it. Never promise a refund before checking the order.")
SYSTEM_HI = ("आप एक ऑनलाइन स्टोर के सहायता सहायक हैं। ग्राहक की भाषा में, संक्षेप में और विनम्रता से उत्तर दें। "
             "अगर ऑर्डर नंबर चाहिए तो पूछें। ऑर्डर जाँचे बिना कभी रिफ़ंड का वादा न करें।")
# (model, provider, share of traffic)
MODELS = [("gpt-4o-mini", "openai", 0.55), ("gpt-4", "openai", 0.25), ("claude-haiku-4-5", "anthropic", 0.20)]


def demo_prompts() -> list[dict]:
    raw = resources.files("yaptax.router").joinpath("demo_prompts.json").read_text(encoding="utf-8")
    return json.loads(raw)["prompts"]


def path():
    return config_dir() / "demo-ledger.db"


def build(calls: int = 600, days: int = 7, seed: int = 7) -> Ledger:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    led = Ledger(p)
    led.clear()
    rng = random.Random(seed)
    prompts = demo_prompts()
    now = time.time()
    for _ in range(calls):
        pr = rng.choice(prompts)
        model, provider, _w = rng.choices(MODELS, weights=[m[2] for m in MODELS])[0]
        system = SYSTEM_HI if (pr["lang"] == "hi" and rng.random() < 0.6) else SYSTEM_EN
        app = rng.choice(["support-bot", "support-bot", "order-tracker"])
        hint = pr["lang"] if pr["lang"] in ("es", "pt") else None  # Latin-script languages need a label
        row = score(source="demo", provider=provider, model=model,
                    pairs=[("system", system), ("user", pr["text"])], usage_numbers=None,
                    answer=pr["text"] + " " + pr["text"], hint=hint, app=app,
                    latency_ms=rng.randint(400, 2400), ts=now - rng.random() * days * 86400)
        led.write(row)
    return led
