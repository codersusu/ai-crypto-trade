"""Identify the open convention on Bybit V5 breakout days.

This is conditional on V5-positive days. An alternative clock may also have
triggered on days without an archive here. No zero is imputed to such days.
"""

from datetime import timedelta
import numpy as np
import pandas as pd
from bybit_trades import COINS, bars, BASE, FIRST, book, read
from public_data import T
from market import csv


def boundaries(official, tape, previous):
    assert len(official) == len(tape) == len(previous)
    assert np.isfinite(official[:, :4]).all() and (tape[:, :4] > 0).all()
    assert np.isfinite(previous).all()

    def near(a, b):
        return np.isclose(a, b, rtol=0, atol=1e-8)

    ref = official[:, 0]
    ticks = tape[:, 0]
    same = near(ref, ticks)
    prior = near(ref, previous)
    high = np.maximum(previous, tape[:, 1])
    low = np.minimum(previous, tape[:, 2])
    return dict(
        minutes=len(ticks),
        first=int(same.sum()),
        previous=int(prior.sum()),
        both=int((prior & same).sum()),
        neither=int((~(prior | same)).sum()),
        inclusive_high=int(near(high, official[:, 1]).sum()),
        inclusive_low=int(near(low, official[:, 2]).sum()),
        inclusive_close=int(near(tape[:, 3], official[:, 3]).sum()),
        open_abs_bp=float(np.abs(ref / ticks - 1).sum() * 1e4),
        over1=int((np.abs(ref / ticks - 1) > 1e-4).sum()),
        maximum_bp=float(np.abs(ref / ticks - 1).max() * 1e4),
    )


def compare(x, y):
    a, b = ({int(k[0]): k[2] for k in z} for z in (x, y))
    both = a.keys() & b.keys()
    return dict(
        v5=len(a),
        actual=len(b),
        common=len(both),
        v5_only=len(a) - len(both),
        actual_only=len(b) - len(both),
        stop_diff=sum(abs(a[t] - b[t]) > 1e-8 for t in both),
        first_v5=min(a) % 1440,
        first_actual=min(b) % 1440 if b else None,
        first_changed=int(bool(b) and min(a) != min(b)),
        no_actual=int(not b),
    )


def replay(asset):
    official = bars(asset, "m1")
    changed = official.copy()
    tickets = book(official).tickets
    dates = np.unique(tickets[:, 0].astype(int) // 1440)
    detail = []
    for j in dates:
        d = FIRST + timedelta(days=int(j))
        i = (d - BASE).days * 1440
        tape, _ = read(asset, d)
        day = official[i : i + 1440]
        audit = boundaries(day, tape, official[i - 1 : i + 1439, 3])
        detail.append(dict(asset=asset, day=str(d), **audit))
        changed[i : i + 1440, :4] = tape[:, :4]
    new = book(changed).tickets
    for j, r in zip(dates, detail, strict=True):
        x = tickets[tickets[:, 0] // 1440 == j]
        y = new[new[:, 0] // 1440 == j]
        r.update(compare(x, y))
    assert sum(r["actual"] for r in detail) == len(new)
    return detail


if __name__ == "__main__":
    csv(
        pd.DataFrame([r for c in COINS for r in replay(c)]), T / "orb_boundaries.csv.gz"
    )
