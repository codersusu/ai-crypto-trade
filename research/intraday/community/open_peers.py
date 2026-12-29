"""Falsification of a US equity opening-time explanation on point-in-time altcoins.

Test only the entry direction. Data availability is measured at the close
of the deciding bar, never conditional on the exit. All cases take long
signals only. The original coin list, announcement and retry rules apply.
"""

from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
import exchange_calendars as xc

from altcoins import (
    Account,
    CAL,
    START,
    LATE,
    SCENARIOS,
    eligible,
    segments,
    build_bars,
    new_floors,
    measure,
    reconstruct,
)
from market import csv
from public_data import T, D1
from uncertainty import inference, logret, weights

MAIN = "NY"
CONTROL = ("nearby", "blind", "early_hour", "late_hour", "weekend")
PERIODS = {
    "whole": (0, len(CAL)),
    "early": (0, START),
    "validation": (START, LATE),
    "late": (LATE, len(CAL)),
    "published": (CAL.get_loc("2025-04-23"), len(CAL)),
}
HOLD = 240


def clocks():
    s = xc.get_calendar("XNYS", start=str(CAL[0].date()), end=str(D1)).schedule
    start = pd.DatetimeIndex(s.open).tz_convert("UTC").tz_localize(None)
    t = CAL[CAL.dayofweek >= 5]
    saturday = (
        (t + pd.Timedelta(hours=9, minutes=30))
        .tz_localize("America/New_York")
        .tz_convert("UTC")
        .tz_localize(None)
    )
    windows = {}
    for name, time in (
        (MAIN, start),
        ("early_hour", start - pd.Timedelta(hours=1)),
        ("late_hour", start + pd.Timedelta(hours=1)),
        ("weekend", saturday),
    ):
        pos = CAL.get_indexer(time.normalize())
        use = pos >= 0
        out = np.full(len(CAL), -1, dtype="i8")
        out[pos[use]] = time[use].hour * 4 + time[use].minute // 15
        assert np.isin(out, [-1, 50, 54, 58, 62]).all()
        windows[name] = out
    assert not ((windows[MAIN] >= 0) & (windows["weekend"] >= 0)).any()
    return windows


def setup(q, starts):
    """For each day and each of 8 bars return the clock, eligibility and direction."""
    assert len(q) == 96 * len(starts)
    top, bot, o, c = (
        q[col].to_numpy().reshape(-1, 96) for col in ("high", "low", "open", "close")
    )
    i = np.arange(len(starts))[:, None]
    j = np.maximum(starts, 0)[:, None]
    bar = j + np.arange(1, 9)
    good = (
        (starts[:, None] >= 0)
        & (top[i, j] > 0)
        & (bot[i, j] > 0)
        & (o[i, bar] > 0)
        & (c[i, bar] > 0)
    )
    signal = good & (o[i, bar] <= top[i, j]) & (c[i, bar] > top[i, j])
    return bar + 1, good, signal


def peers(triggers, usable):
    """Nearest neutral rank, not reused in the same interval. Prefer lower rank number."""
    assert triggers.shape == usable.shape and not (triggers & ~usable).any()
    rows = np.flatnonzero(triggers.any(axis=1))
    out = np.zeros_like(triggers)
    neighbors = []
    for row in rows:
        possible = np.flatnonzero(usable[row] & ~triggers[row]).tolist()
        for k in np.flatnonzero(triggers[row]):
            if not possible:
                break
            j = min(possible, key=lambda i: abs(k - i))
            out[row, j] = True
            neighbors.append(abs(k - j))
            possible.remove(j)
    assert not (out & triggers).any() and not (out & ~usable).any()
    assert (out.sum(axis=1) <= triggers.sum(axis=1)).all()
    return out, neighbors


def entries(a):
    windows = clocks()
    shape = len(CAL) * 96, 36
    masks = {k: np.zeros(shape, dtype=bool) for k in [*windows, "blind", "available"]}
    z = a.z
    rank = z["rank"].to_numpy()
    day = z.day.to_numpy()
    total = 0
    for i, j in segments(z):
        active = (rank[i:j] > 0) & (day[i:j] >= 0) & (day[i:j] < len(CAL))
        if not active.any():
            continue
        take = np.flatnonzero(active)
        t = day[i:j][take]
        k = rank[i:j][take] - 1
        np.testing.assert_array_equal(a.ranks[t, k], take + i)
        # Each 15-min record comes only from this hour of this identity.
        q = build_bars(a, i, j, 15)
        valid = active.nonzero()[0]
        block = q.iloc[(valid[:, None] * 96 + np.arange(96)).ravel()]
        total += len(t)
        for label, w in windows.items():
            bar, good, signal = setup(block, w[t])
            time = t[:, None] * 96 + bar
            assert np.all(bar < 96)
            masks[label][time, k[:, None]] = signal
            if label == MAIN:
                masks["available"][time, k[:, None]] = good
                masks["blind"][time[:, 0], k] = good[:, 0]
    assert total == 34 * len(CAL)
    masks["nearby"], dist = peers(masks[MAIN], masks.pop("available"))
    result = {}
    out = []
    for label in (MAIN, *CONTROL):
        m = masks[label]
        x = np.ascontiguousarray(eligible(m.astype("i1"), HOLD))
        assert not ((x != 0) & ~m).any()
        result[label] = x
        out.append(
            dict(
                rule=label,
                candidates=m.sum(),
                instants=int(m.any(axis=1).sum()),
                after_announcements=x.sum(),
                excluded=m.sum() - x.sum(),
                median_rank_gap=np.median(dist) if label == "nearby" else np.nan,
                sha256=hashlib.sha256(x).hexdigest(),
            )
        )
    return result, pd.DataFrame(out)


def evidence(d):
    x = d[d.period == "late"].pivot(index="day", columns="rule", values="nav")
    assert x.shape == (699, 6)
    a = logret(x[[MAIN]].to_numpy())
    controls = ["cash", *CONTROL]
    q = a - np.column_stack([np.zeros(len(x)), logret(x[list(CONTROL)].to_numpy())])
    results = []
    for size in (30, 90):
        z = inference(q, 365, size, weights(len(q), size))
        results.append(z.assign(benchmark=controls))
    return pd.concat(results, ignore_index=True)


def run():
    a = Account()
    a.rules[:, 1] = new_floors(a.z)
    events, summary = entries(a)
    totals = []
    checks = []
    daily = []
    orders = []
    for rule, s in events.items():
        for period, (start, end) in PERIODS.items():
            for case, cfg in SCENARIOS.items():
                tag = dict(rule=rule, period=period, scenario=case)
                trace = case == "standard"
                d, log = a.run(s, HOLD, start, end, cfg, log=trace)
                r = measure(d)
                assert not r["short_count"]
                if len(d) < 365:
                    r["cagr"] = np.nan
                if trace:
                    f, chk = reconstruct(a, s, HOLD, start, end, cfg, d, log)
                    assert len(f) > 0 and (f.qty > 0).all()
                    checks.append(dict(**tag, **chk))
                    daily.append(
                        d[["nav", "stress_dd", "opened", "turnover"]]
                        .rename(columns={"stress_dd": "stress", "opened": "entries"})
                        .assign(day=np.arange(start, end), **tag)
                    )
                    coins = f.groupby("symbol", sort=False).net.sum()
                    r.update(
                        instruments=len(coins),
                        ex_best5=f.net.sum() - f.net.nlargest(5).sum(),
                        ex_top_coin=f.net.sum() - coins.max(),
                        positive_coins=(coins > 0).sum(),
                    )
                    if period in ("whole", "late"):
                        orders.append(f.assign(**tag))
                totals.append(dict(**tag, **r))
        print(rule, len(totals), flush=True)
    daily = pd.concat(daily, ignore_index=True)
    assert len(totals) == 300 and len(checks) == 30
    for label, x in (
        ("timeline", summary),
        ("performance", pd.DataFrame(totals)),
        ("accounting", pd.DataFrame(checks)),
        ("daily", daily),
        ("tickets", pd.concat(orders, ignore_index=True)),
        ("uncertainty", evidence(daily)),
    ):
        csv(
            x,
            T
            / (
                "open_peers_"
                + label
                + (".csv" if label in ("timeline", "uncertainty") else ".csv.gz")
            ),
        )


if __name__ == "__main__":
    run()
