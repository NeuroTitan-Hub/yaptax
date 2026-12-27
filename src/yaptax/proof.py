"""How much money did routing really save? The open maths behind `yaptax autopilot prove`.

A before-and-after comparison can be fooled: traffic changes, prices change, answers get longer. So the router
keeps a random control group. While a language is being switched, each conversation is assigned by chance either
to the new model or to the baseline, in the same hours and with the same kind of users. The saving is the
difference between the two groups.

This file turns the counts from that comparison into a saving with a range. It is deliberately public: anyone who
pays for a saving must be able to recompute it.

1. Unit. One conversation, not one request: requests inside a conversation are not independent.
2. Adjustment. Before a conversation is routed we know what its first request should cost on the baseline.
   Long conversations cost more in both groups, so we remove the part of the cost that this number explains
   (regression adjustment, also known as CUPED). It was fixed before the coin was tossed, so it adds no bias.
3. Range. You may look at the result every day and stop when you like. An ordinary 95% interval breaks when it is
   checked repeatedly, so we use a confidence sequence, which is built to stay right at every look (Waudby-Smith,
   Arbour, Sinha, Kennedy, Ramdas: "Time-uniform central limit theory and asymptotic confidence sequences").
   It is wider than an ordinary interval. That is the price of being allowed to peek.
4. What counts as proven. The low end of the range, minus what the quality checks cost, never below zero.

Only the standard library is used. The input is counts and sums. No text and no identifiers.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

ALPHA = 0.05
MIN_UNITS = 100      # fewer conversations than this in either group: no claim for that part
TUNED_FOR = 5000     # conversations at which the range is tightest; it stays valid at any size
WITH_TOOLS = "+tools"  # chats with tools are counted apart from plain ones: "hin_Deva" and "hin_Deva+tools"


@dataclass(frozen=True)
class Sums:
    """Counts and sums for one group: y is what a conversation cost, x its estimated baseline cost beforehand."""
    n: int = 0
    y: float = 0.0
    yy: float = 0.0
    x: float = 0.0
    xx: float = 0.0
    xy: float = 0.0

    def __add__(self, o: "Sums") -> "Sums":
        return Sums(self.n + o.n, self.y + o.y, self.yy + o.yy, self.x + o.x, self.xx + o.xx, self.xy + o.xy)

    @classmethod
    def of(cls, pairs) -> "Sums":
        """From (y, x) pairs, one per conversation."""
        s = cls()
        for y, x in pairs:
            s = s + cls(1, y, y * y, x, x * x, x * y)
        return s

    @classmethod
    def from_dict(cls, d: dict) -> "Sums":
        return cls(int(d["n"]), *(float(d[k]) for k in ("y", "yy", "x", "xx", "xy")))

    def to_dict(self) -> dict:
        return {"n": self.n, "y": self.y, "yy": self.yy, "x": self.x, "xx": self.xx, "xy": self.xy}

    def centred(self) -> tuple[float, float, float]:
        """Sums of squares around the group's own mean: (yy, xx, xy)."""
        if self.n == 0:
            return 0.0, 0.0, 0.0
        return (max(0.0, self.yy - self.y ** 2 / self.n), max(0.0, self.xx - self.x ** 2 / self.n),
                self.xy - self.x * self.y / self.n)


@dataclass(frozen=True)
class Part:
    """One language under one policy version: the smallest piece in which the split was the same throughout."""
    lang: str
    model: str
    epoch: str
    treated: int
    held: int
    enough: bool           # both groups reached MIN_UNITS
    saving: float = 0.0    # total over the treated conversations
    var: float = 0.0       # variance of that total
    spent: float = 0.0     # what the treated conversations did cost


def compare(treat: Sums, hold: Sums) -> tuple[float, float]:
    """(saving per conversation, its variance), adjusted for the cost we expected before routing."""
    tyy, txx, txy = treat.centred()
    hyy, hxx, hxy = hold.centred()
    slope = (txy + hxy) / (txx + hxx) if txx + hxx > 0 else 0.0

    def residual(yy: float, xx: float, xy: float, n: int) -> float:
        return max(0.0, yy - 2 * slope * xy + slope * slope * xx) / max(1, n - 2)

    gap = (hold.y / hold.n - treat.y / treat.n) - slope * (hold.x / hold.n - treat.x / treat.n)
    return gap, residual(tyy, txx, txy, treat.n) / treat.n + residual(hyy, hxx, hxy, hold.n) / hold.n


def width(n: int, alpha: float = ALPHA, tuned_for: int = TUNED_FOR) -> float:
    """How many standard errors wide the range is on each side, after n conversations. An ordinary 95% interval
    uses 1.96; this uses about 3, and in exchange you can look at any time."""
    a = -2 * math.log(alpha)
    rho2 = (a + math.log(a + 1)) / tuned_for
    v = n * rho2
    return math.sqrt(2 * (v + 1) / v * math.log(math.sqrt(v + 1) / alpha))


@dataclass
class Proof:
    parts: list[Part] = field(default_factory=list)
    saving: float = 0.0       # best estimate, before the cost of checks
    low: float = 0.0
    high: float = 0.0
    check_cost: float = 0.0   # what the quality checks cost: extra answers plus the judge
    spent: float = 0.0        # what the switched conversations cost
    conversations: int = 0
    alpha: float = ALPHA

    @property
    def claimable(self) -> bool:
        return any(p.enough for p in self.parts)

    @property
    def would_have_cost(self) -> float:
        return self.spent + self.saving

    @property
    def share(self) -> float:
        """The saving as a share of what the switched conversations would have cost."""
        return self.saving / self.would_have_cost if self.would_have_cost > 0 else 0.0

    @property
    def net(self) -> float:
        return self.saving - self.check_cost

    @property
    def proven(self) -> float:
        """The number a bill may be based on."""
        return max(0.0, self.low - self.check_cost) if self.claimable else 0.0


def prove(counts: dict, lang: str | None = None, model: str | None = None, alpha: float = ALPHA) -> Proof:
    """The saving in an export from `yaptax autopilot export`, for everything or for one language or model."""
    groups: dict[tuple[str, str, str], dict[str, Sums]] = defaultdict(lambda: {"treat": Sums(), "hold": Sums()})
    for c in counts.get("cells", []):
        if not c["model"] or (lang and c["lang"] != lang) or (model and c["model"] != model):
            continue
        key = (c["lang"], c["model"], c["epoch"])
        groups[key][c["arm"]] = groups[key][c["arm"]] + Sums.from_dict(c)
    out = Proof(alpha=alpha)
    total_var = 0.0
    n = 0
    for (lg, m, ep), g in sorted(groups.items()):
        t, h = g["treat"], g["hold"]
        if min(t.n, h.n) < MIN_UNITS:
            out.parts.append(Part(lg, m, ep, t.n, h.n, False))
            continue
        gap, var = compare(t, h)
        p = Part(lg, m, ep, t.n, h.n, True, gap * t.n, var * t.n * t.n, t.y)
        out.parts.append(p)
        out.saving += p.saving
        out.spent += p.spent
        total_var += p.var
        n += t.n + h.n
    out.conversations = n
    if n:
        half = width(n, alpha) * math.sqrt(total_var)
        out.low, out.high = out.saving - half, out.saving + half
    out.check_cost = sum(float(q.get("check_cost", 0.0)) for q in counts.get("checks", [])
                         if (not lang or q["lang"] == lang) and (not model or q["model"] == model))
    return out


def _usd(v: float) -> str:
    a = abs(v)
    s = f"{a:,.2f}" if a >= 1 else f"{a:.4f}" if a >= 0.0001 or a == 0 else f"{a:.2e}"
    return ("-" if v < 0 else "") + "$" + s


def label(key: str) -> str:
    """"hin_Deva+tools" -> "Hindi, with tools"."""
    from . import index

    code = key.removesuffix(WITH_TOOLS)
    lang = index.languages().get(code)
    return (lang.name if lang else code) + (", with tools" if key != code else "")


def receipt(counts: dict) -> str:
    """A savings receipt in markdown. Anyone with the same counts gets the same receipt."""
    import hashlib
    import json
    import time

    from . import __version__

    p = prove(counts)
    L = ["# Savings receipt", ""]
    if counts.get("first") and counts.get("last"):
        a, b = (time.strftime("%Y-%m-%d", time.gmtime(counts[k])) for k in ("first", "last"))
        L += [f"{a} to {b} (UTC)" if a != b else f"{a} (UTC)", ""]
    if not p.claimable:
        L += [f"**Nothing proven yet.** A claim needs at least {MIN_UNITS} conversations on the new model and "
              f"{MIN_UNITS} in the control group, in the same language.", ""]
    else:
        L += [f"**Proven saving: {_usd(p.proven)}** on {sum(x.treated for x in p.parts if x.enough):,} switched "
              f"conversations, after paying for the quality checks.", "",
              "| | |", "|---|---:|",
              f"| Cost of the switched conversations | {_usd(p.spent)} |",
              f"| Best estimate of their cost on {counts['baseline']} | {_usd(p.would_have_cost)} |",
              f"| Best estimate of the saving | {_usd(p.saving)} ({p.share:.0%}) |",
              f"| Range, right at every look ({1 - p.alpha:.0%}) | {_usd(p.low)} to {_usd(p.high)} |",
              f"| Quality checks (extra answers and the judge) | {_usd(p.check_cost)} |",
              f"| **Proven: low end of the range minus checks** | **{_usd(p.proven)}** |", ""]
    by: dict[tuple[str, str], list[Part]] = defaultdict(list)
    for x in p.parts:
        by[(x.lang, x.model)].append(x)
    if by:
        L += ["| Language | Model | Switched | Control group | Saving | Answers checked | Not worse |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for (lg, m), xs in sorted(by.items()):
        q = [c for c in counts.get("checks", []) if c["lang"] == lg and c["model"] == m]
        judged, good = sum(c["judged"] for c in q), sum(c["good"] for c in q)
        ok = [x for x in xs if x.enough]
        L.append(f"| {label(lg)} | {m} | {sum(x.treated for x in xs):,} | {sum(x.held for x in xs):,} | "
                 + (_usd(sum(x.saving for x in ok)) if ok else "too few yet")
                 + f" | {judged:,} | {f'{good / judged:.0%}' if judged else 'n/a'} |")
    core = {k: counts.get(k) for k in ("baseline", "first", "last", "cells", "checks")}
    digest = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    L += ["", "How this was measured: conversations were assigned by chance to the new model or to the control group, "
              "at the same time, so a change in traffic can not look like a saving. Prices are the ones in the router "
              "config. The judge is a model, not a person.", "",
          f"Recompute it: `yaptax autopilot prove counts.json` (yaptax {__version__}, open source). "
          f"Counts fingerprint: `{digest[:16]}`", ""]
    return "\n".join(L)
