"""Independent audit of maintenance periods, queued exits and stop gaps."""

from __future__ import annotations

import argparse
from datetime import date
import numpy as np
import pandas as pd
import zstandard as zstd

from market import csv
from public_data import T, CACHE
from recipes import SOURCE_DATES
from tape import restore
from venue_data import VENUES, JAN, COINS, read_bf
from venues import root, stamp_file, stamp


def bounds():
    # https://bitfinex.statuspage.io/incidents/j61mr1l2844v
    # Planned for 08:00. 22:15:04 update announced re-opening at 22:25.
    d = (date(2026, 3, 25) - JAN).days * 86400
    return d + 8 * 3600, d + 22 * 3600 + 25 * 60


def extract(c):
    start, end = bounds()
    for v, _, snap in read_bf(c, "tape"):
        offset = (date.fromisoformat(v["day"]) - JAN).days * 86400
        limit = (date.fromisoformat(v["until"]) - JAN).days * 86400
        if offset <= start and end <= limit:
            a = restore(zstd.ZstdDecompressor().decompress(snap.read_bytes()))
            x = a[start - offset : end - offset]
            return dict(
                halted_seconds=len(x),
                printed_seconds=int(np.count_nonzero(x[:, 0])),
                notional_floor=int(x[:, 4].sum()),
            )
    raise AssertionError(c)


def during(t, a, b):
    return (t >= a) & (t < b)


def overlaps(tickets, fills, a, b):
    # Entry/exit refer to actual fills. A position just closed at a counts
    # as a trade inside the interval. Closing at b was still exposed.
    return dict(
        trades=len(tickets),
        positions=int(((tickets.entry < b) & (tickets.exit >= a)).sum()),
        requests=int(during(fills.request, a, b).sum()),
        fills=int(during(fills.second, a, b).sum()),
    )


def inspect(c, trades, legs):
    a, b = bounds()
    facts = dict(asset=c, **extract(c))
    for label, rules in [("signals", SOURCE_DATES), ("baseline", ["CLOCK", "HOLD"])]:
        t = trades[trades.rule.isin(rules)]
        f = legs[legs.rule.isin(rules)]
        rec = overlaps(t, f, a, b)
        if label == "signals":
            assert rec["positions"] == rec["fills"] == 0
        yield dict(**facts, group=label, **rec)
    for name in ("GRID", "PMM"):
        path = CACHE / "grid" / f"{c}_Bitfinex" / f"year_{name}.parquet"
        f = pd.read_parquet(path)
        # Last trade may be open. Count entry at a and exit at a consistently.
        before = f.loc[f.second < a, "units"].sum()
        here = during(f.second, a, b)
        assert f.second.is_monotonic_increasing
        yield dict(
            **facts,
            group=name,
            trades=int((f.why == 0).sum()),
            positions=int(before != 0) + int((here & (f.why == 0)).sum()),
            requests=int(during(f.submit, a, b).sum()),
            fills=int(here.sum()),
        )


def delay(t):
    wait = t.exit - t.close_request
    assert (wait >= 0).all() and (wait == t.exit_wait).all()
    stops = t[(t.reason == 3) & (t.first_partial < 0)]
    assert (stops.stop > 0).all()
    bp = 10000 * stops.side * (stops.stop - stops.exit_px) / stops.stop
    return dict(
        closed=len(t),
        waited=int((wait > 0).sum()),
        over_60=int((wait > 60).sum()),
        over_300=int((wait > 300).sum()),
        over_4h=int((t.exit - t.entry > 14400).sum()),
        median_s=wait.median(),
        p95_s=wait.quantile(0.95),
        p99_s=wait.quantile(0.99),
        max_s=wait.max(),
        stops=len(bp),
        stop_mean_bp=bp.mean(),
        stop_p95_bp=bp.quantile(0.95),
        stop_max_bp=bp.max(),
        stop_over_10=int((bp > 10).sum()),
        stop_over_50=int((bp > 50).sum()),
    )


def main(selected):
    checks, rows = [], []
    for v in selected:
        for c in COINS:
            folder = root(c, v)
            assert stamp_file(folder).read_text().strip() == stamp().strip()
            t = pd.read_parquet(folder / "tickets.parquet")
            f = pd.read_parquet(folder / "fills.parquet")
            assert len(t) == int((f.why == 0).sum())
            if v == "Bitfinex":
                checks.extend(inspect(c, t, f))
            s = t[t.rule.isin(SOURCE_DATES)]
            for k in ("combined", *SOURCE_DATES):
                rows.append(
                    dict(
                        venue=v,
                        asset=c,
                        rule=k,
                        **delay(s if k == "combined" else s[s.rule == k]),
                    )
                )
    if checks:
        status = pd.DataFrame(checks)
        csv(status, T / "halt.csv")
        print(status.to_string(index=False))
    r = pd.DataFrame(rows)
    print(r[r.rule == "combined"].round(3).to_string(index=False))
    csv(r, T / "exit_delays.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("venues", nargs="+", choices=VENUES)
    main(p.parse_args().venues)
