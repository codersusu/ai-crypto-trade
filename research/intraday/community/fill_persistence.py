"""Conditional next-month evidence using only the first eligible month per key.

Counts are aggregated locally. The association null assumes addresses are
exchangeable within each pre-defined past-activity stratum. It is not a
model of who owns multiple wallets, copies a signal or shares the same risk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from public_fills import COINS, MONTHS
from fill_collect import read_month
from fill_tables import descriptive, grouped, follow, progression
from fill_cohorts import transfer
from market import csv
from public_data import T


def holm(p):
    p = np.asarray(p, dtype=float)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1 + 1e-8).all()
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(
        1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    )
    return out


def conditional(strata):
    """Fixed margins of each 2x2 table. Number of repeat positives is hypergeometric."""
    probability = np.ones(1)
    offset = observed = informative = overlap = 0
    expected = 0.0
    excess = 0.0
    harmonic = 0.0
    for n, w, f, r in strata:
        assert n > 0 and max(0, w + f - n) <= r <= min(w, f) and max(w, f) <= n
        lo = max(0, w + f - n)
        hi = min(w, f)
        observed += r
        expected += w * f / n
        offset += lo
        if w and w < n:
            overlap += n
            excess += r - w * f / n
            harmonic += w * (n - w) / n
        if hi > lo:
            informative += 1
            q = hypergeom.pmf(np.arange(lo, hi + 1), n, f, w)
            probability = np.convolve(probability, q / q.sum())
    assert np.isclose(probability.sum(), 1)
    values = np.arange(len(probability)) + offset
    assert np.isclose(values @ probability, expected)
    limits = values[np.searchsorted(np.cumsum(probability), [0.025, 0.975])]
    return dict(
        strata=len(strata),
        nonconstant=informative,
        mixed=overlap,
        observed=observed,
        expected=expected,
        random_025=limits[0],
        random_975=limits[1],
        within_gap=excess / harmonic if harmonic else np.nan,
        p_repeat=min(1.0, probability[values >= observed].sum()),
    )


def prepare(t):
    x = t.drop_duplicates("key", keep="first").copy()
    assert x.period.is_monotonic_increasing and x.key.is_unique
    x["passive"] = x.maker_volume >= 0.5 * x.volume
    # Tied turnover gets the same quartile, no outcome-based tie breaking.
    rank = x.groupby("period").volume.rank(method="average", pct=True)
    x["quartile"] = np.ceil(4 * rank).astype(int)
    return x


def evidence(x, kind):
    assessed = x[x.match].copy()
    if kind == "remained":
        assessed = assessed[assessed.active]
    if kind == "clean":
        assessed = assessed[~assessed.period.isin([4, 5, 6])]
    if kind == "regular":
        assessed["win"] = assessed.net_regular > 0
        assessed["again"] = assessed.next_net_regular > 0
    else:
        assessed["win"] = assessed.net > 0
        assessed["again"] = assessed.next_net > 0
    assessed["both"] = assessed.win & assessed.again
    winners = assessed[assessed.win]
    others = assessed[~assessed.win]
    groups = assessed.groupby(["period", "passive", "quartile"])
    tables = [
        (len(g), int(g.win.sum()), int(g.again.sum()), int(g.both.sum()))
        for _, g in groups
    ]
    facts = dict(
        n=len(x),
        unmatched=(~x.match).sum(),
        assessed=len(assessed),
        inactive=(~assessed.active).sum(),
        transitions=assessed.period.nunique(),
        prior_positive=len(winners),
        prior_other=len(others),
        next_positive=assessed.again.sum(),
        repeat_positive=winners.again.sum(),
        newly_positive=others.again.sum(),
        winners_continue=winners.active.mean(),
        others_continue=others.active.mean(),
        winners_share=winners.again.mean(),
        others_share=others.again.mean(),
        difference=winners.again.mean() - others.again.mean(),
        next_med_winners=winners.next_net.median(),
        next_med_others=others.next_net.median(),
    )
    return dict(**facts, **conditional(tables))


def panel(c):
    lag = None
    sequence = []
    clean = []
    eligible = []
    for d in MONTHS:
        x = read_month(c, d)
        if d.month not in (5, 7):
            eligible.append(x[x.primary])
        if lag is not None:
            v = transfer(lag, x).assign(period=d.month - 1)
            sequence.append(v)
            if d.month in (2, 3, 4):
                clean.append(v)
        lag = x[x.primary]
    selection = pd.concat(eligible, ignore_index=True)
    participants = [
        dict(asset=c, period="no_may_july", group=k, **descriptive(g))
        for k, g in grouped(selection).items()
        if k in ("primary", "small", "maker80", "taker80", "strict_cash")
    ]
    links = [
        dict(asset=c, next_month="no_may_july", group=k, **follow(g))
        for k, g in progression(pd.concat(clean, ignore_index=True)).items()
    ]
    first = prepare(pd.concat(sequence, ignore_index=True))
    outcomes = []
    for label, a in (("primary", first), ("small", first[first.small])):
        for kind in ("registered", "remained", "clean", "regular"):
            outcomes.append(dict(asset=c, group=label, case=kind, **evidence(a, kind)))
    return outcomes, participants, links


def run():
    data = [panel(c) for c in COINS]
    results = [
        pd.DataFrame([row for table in data for row in table[j]]) for j in range(3)
    ]
    p = results[0]
    primary = p["case"].eq("registered")
    assert primary.sum() == 4
    p.loc[primary, "holm"] = holm(p.loc[primary, "p_repeat"])
    for frame, name in zip(
        results, ("continuity", "clean", "clean_follow"), strict=True
    ):
        csv(frame, T / f"public_{name}.csv")


if __name__ == "__main__":
    run()
