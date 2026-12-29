"""Reproduce the *diagnostic score* of a public daily script, not a portfolio.

The positional pairing deliberately ignores timestamps to test that failure
mode. Never pass any of these positions or scores to an account simulator.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from spread_data import MAJORS, AUDITS, BF
from public_data import SRC, T, sha
from market import csv

PUBLISHED = {
    "ETH": (4.744124, 1.158460),
    "LTC": (3.182864, -1.808723),
    "XRP": (3.630110, 2.060752),
}


def series(c, section, receipt):
    f = BF / f"{section}_{c}.json"
    assert sha(f) == receipt.loc[(section, c), "sha256"]
    x = np.array(json.loads(f.read_bytes()), dtype="f8")
    index = pd.to_datetime(x[:, 0].astype("i8"), unit="ms", utc=True)
    assert index.is_unique and index.is_monotonic_increasing
    return pd.Series(x[:, 2], index=index, name=c)


def positions(p):
    a, b = p.T
    h = a[:60] @ b[:60] / (b[:60] @ b[:60])
    spread = a - h * b
    z = (spread - spread[:60].mean()) / spread[:60].std(ddof=1)
    target = np.select(
        [z <= -1, z >= 1, np.abs(z) <= 0.5], [1.0, -1.0, 0.0], default=np.nan
    )
    w = pd.Series(target).ffill().shift().to_numpy()
    r = np.r_[[np.nan], np.diff(a) / a[:-1] - np.diff(b) / b[:-1]]
    # The source treats the first finite position (including flat) as
    # a change and charges one flat 0.001 for every change or full flip.
    turn = np.isfinite(w) & (w != np.r_[np.nan, w[:-1]])
    pnl = np.nan_to_num(r * w) - turn * 0.001
    return pnl, w, turn, h


def report(a, b, label, aligned):
    if aligned:
        days = a.index.intersection(b.index)
        a, b = a.loc[days], b.loc[days]
    else:
        n = min(len(a), len(b))
        a, b = a.iloc[:n], b.iloc[:n]
    n = len(a)
    out = []
    gap = (b.index - a.index).total_seconds().to_numpy() / 86400
    if n >= 60:
        pnl, w, changed, hedge = positions(np.column_stack([a, b]))
    for j, (part, start, stop) in enumerate([("train", 0, 60), ("test", 61, 119)]):
        take = slice(start, stop)
        count = len(gap[take])
        row = dict(
            section=label,
            other=b.name,
            alignment="utc" if aligned else "row",
            part=part,
            rows=n,
            count=count,
            mismatched=np.sum(gap[take] != 0),
            published=PUBLISHED[b.name][j],
        )
        if count:
            row.update(
                btc_first=str(a.index[start].date()),
                other_first=str(b.index[start].date()),
                btc_last=str(a.index[start + count - 1].date()),
                other_last=str(b.index[start + count - 1].date()),
                max_offset_days=np.max(abs(gap[take])),
                btc_calendar_gaps=(np.diff(a.index[take].asi8) > 86400 * 1e9).sum(),
                other_calendar_gaps=(np.diff(b.index[take].asi8) > 86400 * 1e9).sum(),
            )
        if count >= 2 and n >= 60:
            pp = pnl[take]
            sd = pp.std(ddof=1)
            sh = pp.mean() * np.sqrt(252) / sd if sd > 0 else np.nan
            row.update(
                sharpe=sh,
                full_window=count == stop - start,
                changes=changed[take].sum(),
                nonflat=np.nansum(abs(w[take])),
                hedge=hedge,
                same_score=np.isclose(sh, row["published"], atol=5.0e-7, rtol=0.0),
            )
        out.append(row)
    return out


if __name__ == "__main__":
    receipt = pd.read_csv(SRC / "spread_days.csv").set_index(
        ["section", "asset"], verify_integrity=True
    )
    rows = []
    for section in AUDITS:
        a = series("BTC", section, receipt)
        for c in MAJORS[1:]:
            b = series(c, section, receipt)
            for aligned in (False, True):
                rows.extend(report(a, b, section, aligned))
    x = pd.DataFrame(rows)
    assert len(x) == 48 and not x.loc[x.alignment == "utc", "mismatched"].any()
    csv(x, T / "spread_audit.csv")
