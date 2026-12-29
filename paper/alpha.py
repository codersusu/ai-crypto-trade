"""Forward diagnostics only. None of these outputs change selection or risk."""

from collections import defaultdict
from math import fsum, sqrt
from statistics import fmean

from . import DAY

HORIZONS = (1, 3, 7)
WINDOWS = (30, 90)
METRICS = ("ic", "spread", "early", "dispersion")


def midranks(a):
    indices = sorted(range(len(a)), key=a.__getitem__)
    ranks = [0.0] * len(a)
    i = 0
    while i < len(a):
        j = i + 1
        while j < len(a) and a[indices[i]] == a[indices[j]]:
            j += 1
        for ix in indices[i:j]:
            ranks[ix] = (i + j - len(a)) / 2
        i = j
    return ranks


def spearman(a, b):
    x, y = midranks(a), midranks(b)
    den = sqrt(fsum(v * v for v in x) * fsum(v * v for v in y))
    return fsum(u * v for u, v in zip(x, y, strict=True)) / den if den else None


def observation(group, scores, close, entry, exit_):
    """Fixed baskets, including missing members in the coverage denominator.

    The IC uses only observed matched pairs. No substitution for missing tails.
    Both pre-entry and post-entry spreads use the exact same symbols.
    """
    ids = sorted(scores, key=lambda k: (scores[k], k))
    n = 2 if group == "F" else 3
    valid = [k for k in ids if close.get(k, 0) > 0 and entry.get(k, 0) > 0 and exit_.get(k, 0) > 0]
    forward = {k: exit_[k] / entry[k] - 1 for k in valid}
    z = dict(
        total=len(ids),
        paired=len(valid),
        ic=None,
        spread=None,
        early=None,
        dispersion=None,
        long=None,
        short=None,
    )
    if len(valid) < 10:
        return z
    z["ic"] = spearman([scores[k] for k in valid], list(forward.values()))
    mu = fmean(forward.values())
    z["dispersion"] = sqrt(fmean((r - mu) ** 2 for r in forward.values()))
    top, bottom = ids[-n:], ids[:n]
    if all(k in forward for k in top + bottom):
        z["long"] = fmean(forward[k] for k in top)
        z["short"] = -fmean(forward[k] for k in bottom)
        z["spread"] = z["long"] + z["short"]
        z["early"] = fmean(entry[k] / close[k] for k in top) - fmean(entry[k] / close[k] for k in bottom)
    return z


def mature(day, current, previous):
    """A cohort's timestamp is its entry date. Maturity requires a later completed VWAP."""
    for h in HORIZONS:
        cohort = previous.get(day - h * DAY)
        if not cohort:
            continue
        prices = {
            k: px
            for k, px in current["entry"].items()
            if k in cohort["listings"] and current["listings"].get(k) == cohort["listings"][k]
        }
        for g, scores in cohort["groups"].items():
            yield {
                "day": day,
                "origin": day - h * DAY,
                "pool": g,
                "h": h,
                **observation(g, scores, cohort["closes"], cohort["entry"], prices),
            }


def window(rows, end, size):
    """Last N calendar dates, never quietly replace missing dates with older data."""
    selected = [r for r in rows if end - size * DAY < r["day"] <= end]
    z = dict(days=len(selected), n=size, valid=0, coverage=None)
    n = sum(r["total"] for r in selected)
    if n:
        z["coverage"] = sum(r["paired"] for r in selected) / n
    complete = [r for r in selected if r["ic"] is not None and r["spread"] is not None]
    z["valid"] = len(complete)
    z["ready"] = len(selected) == size and len(complete) >= 0.9 * size and (z["coverage"] or 0.0) >= 0.95
    for k in METRICS + ("long", "short"):
        z[k] = fmean(r[k] for r in complete) if complete else None
    return z


def summarize(rows, reference, end):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["pool"], r["h"]].append(r)
    result = {}
    for g in "CEF":
        for h in HORIZONS:
            for n in WINDOWS:
                key = f"{g}/{h}/{n}"
                s = window(grouped[g, h], end, n)
                ref = reference.get(key, {})
                ready = s["ready"] and bool(ref)
                weak = ready and s["ic"] < ref["ic"]["p10"] and s["spread"] < ref["spread"]["p10"]
                early = ready and s["early"] > ref["early"]["p90"] and s["spread"] < ref["spread"]["p10"]
                result[key] = dict(**s, weak=weak, crowding=early, ref=ref)
    return result
