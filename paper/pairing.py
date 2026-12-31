"""Paired execution experiment on the existing six books.

Take a single branch immediately before the first day's funding/retirements.
Never reset the shadow to the primary. Measure both before the next hour's
funding on exactly the same completed-hour marks, including unfilled hours.
"""

from copy import deepcopy
from math import fsum

from . import BOOKS, DAY, HOUR, bookfill
from .ledger import Incomplete, value


def pending():
    return dict(start=bookfill.START, asof=None, cards={}, history=[])


def fork(s, t):
    if t % DAY or t < bookfill.START or "shadow" in s or s["pending"]:
        raise Incomplete("Invalid execution comparison boundary")
    shadow = {k: deepcopy(s[k]) for k in ("books", "money", "closed")}
    shadow.update(start=t, pending={}, credits={}, work={}, daily=[], stats={})
    for name, book in s["books"].items():
        nav, _ = value(book, s["closed"])
        if nav <= 0:
            raise Incomplete("Nonpositive opening value for paired comparison")
        shadow["stats"][name] = dict(
            base=nav,
            fees=book["fees"],
            funding=book["funding"],
            primary=dict(peak=nav, mdd=0.0, ask=0.0, turn=0.0),
            shadow=dict(peak=nav, mdd=0.0, ask=0.0, turn=0.0),
        )
    s["shadow"] = shadow
    return shadow


def _side(book, marks, seed, side, fills):
    a = seed[side]
    nav, _ = value(book, marks)
    a["peak"] = max(a["peak"], nav)
    dd = min(0.0, nav / a["peak"] - 1)
    a["mdd"] = min(a["mdd"], dd)
    a["ask"] += fsum(abs(r["ask"] * r["ref"]) for r in fills)
    a["turn"] += fsum(abs(r["qty"] * r["ref"]) for r in fills)
    return dict(
        nav=nav,
        ret=nav / seed["base"] - 1,
        dd=dd,
        mdd=a["mdd"],
        fees=book["fees"] - seed["fees"],
        funding=book["funding"] - seed["funding"],
        turn=a["turn"],
        ratio=a["turn"] / a["ask"] if a["ask"] else None,
        stopped=book["stopped"],
    )


def mark(s, t, primary, legacy):
    """Update high water marks once per completed hour. Keep a bounded public series."""
    z = s["shadow"]
    if t != z.get("asof", z["start"] - HOUR) + HOUR:
        raise Incomplete("Non-contiguous paired valuation")
    z["asof"] = t
    cards = {}
    for name in BOOKS:
        seed = z["stats"][name]
        cards[name] = dict(
            base=seed["base"],
            primary=_side(s["books"][name], s["closed"], seed, "primary", primary.get(name, [])),
            shadow=_side(z["books"][name], s["closed"], seed, "shadow", legacy.get(name, [])),
        )
    point = dict(
        ts=t,
        values={k: [a["primary"]["ret"], a["shadow"]["ret"]] for k, a in cards.items()},
    )
    history = z["daily"] + [point]
    history = [r for r in history if r["ts"] >= t - 90 * DAY]
    if t % DAY == 0:
        z["daily"] = history
    return dict(start=z["start"], asof=t, cards=cards, history=history)
