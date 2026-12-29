"""Anonymous cross-venue vote transfer with delayed, completed-minute decisions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fill_collect import DAILY
from public_fills import JAN, END, MONTHS, COINS, cal
from public_data import T
from fill_math import BANDS
from recipes import Signals
from market import csv
from execution import Case, replay
from venue_data import FEES, load, venue_grid
from ledger import verify
from research import stat
from uncertainty import weights, logret, inference

H = (60, 15, 240)
LEFT = (MONTHS[1] - JAN).days
RIGHT = (END - JAN).days


def read(c):
    summary = []
    keep = []
    for d in cal(JAN, END):
        a = np.load(DAILY / str(d) / "minutes.npz")[c]
        assert a.shape == (3, 1440, 2) and (a >= 0).all()
        allowed = d >= MONTHS[1] and d.day >= 3
        if allowed:
            for j, label in enumerate(BANDS):
                b = a[j]
                summary.append(
                    dict(
                        asset=c,
                        band=label,
                        day=str(d),
                        buys=b[:, 0].sum(),
                        sells=b[:, 1].sum(),
                        populated=int((b.sum(1) > 0).sum()),
                        mixed=int((b.min(1) > 0).sum()),
                        ties=int(((b[:, 0] == b[:, 1]) & (b[:, 0] > 0)).sum()),
                        multi=int((b.sum(1) > 1).sum()),
                    )
                )
        else:
            a[:] = 0
        keep.append(a)
    return np.concatenate(keep, axis=1), summary


def schedule(v, horizon):
    assert len(v.shape) == 2 and v.shape[1] == 2 and horizon in H
    side = np.sign(v[:, 0] - v[:, 1])
    proposed = np.flatnonzero(side) + 1
    chosen = []
    ready = 0
    for m in proposed:
        if m + horizon + 8 > len(v):  # fixed end-of-period flattening reserve
            break
        if m >= ready:
            chosen.append(m)
            ready = m + horizon + 3
    ts = np.array(chosen, "i4")
    trades = np.zeros((len(ts), 7))
    trades[:, 0] = ts
    trades[:, 1] = side[ts - 1]
    ends = ts + horizon
    return Signals(trades, ends, ends)


def scenarios(v):
    fee = FEES[v]
    return {
        "standard": Case(fee, 1, 10),
        "fast": Case(fee, 1, 2),
        "slow": Case(fee, 1, 120),
        "free": Case(0, 0, 10),
        "stress": Case(fee, 7, 10),
    }


def run():
    performance = []
    accounting = []
    daily = []
    counts = []
    for c in COINS:
        votes, details = read(c)
        counts.extend(details)
        for v in ("USDT", "USDC"):
            m = load(c, v)
            g = venue_grid(m, v)
            for i, label in enumerate(BANDS):
                for h in H:
                    e = schedule(votes[i], h)
                    for key, cfg in scenarios(v).items():
                        tag = dict(
                            asset=c, venue=v, band=label, horizon=h, scenario=key
                        )
                        d, r, f = replay(e, m.seconds, g, cfg, LEFT, RIGHT)
                        assert (r.close_request - r.entry == h * 60).all()
                        audit = verify(d, r, f, cfg, g, m.seconds)
                        accounting.append({**tag, **audit})
                        info = stat(d, r)
                        info.update(start=str(MONTHS[1]), stop=str(END))
                        performance.append({**tag, **info})
                        if key == "standard":
                            daily.append(
                                d[
                                    [
                                        "nav",
                                        "stress",
                                        "entries",
                                        "gross",
                                        "fee",
                                        "cost",
                                        "paid",
                                        "received",
                                    ]
                                ]
                                .reset_index()
                                .assign(**tag)
                            )
            del g, m
    assert len(performance) == 180
    for name, r in (
        ("performance", performance),
        ("accounting", accounting),
        ("minutes", counts),
    ):
        csv(pd.DataFrame(r), T / ("transfer_" + name + ".csv.gz"))
    nav = pd.concat(daily, ignore_index=True)
    csv(nav, T / "transfer_daily.csv.gz")
    table = nav.pivot(
        index="day", columns=["asset", "venue", "band", "horizon"], values="nav"
    )
    index = table.columns.to_frame(index=False)
    assert table.shape == (RIGHT - LEFT, 36)
    y = logret(table.to_numpy())
    rows = []
    for k in (30, 90):
        z = inference(y, len(y), k, weights(len(y), k))
        rows.append(pd.concat([index, z], axis=1))
    csv(pd.concat(rows, ignore_index=True), T / "transfer_uncertainty.csv")


if __name__ == "__main__":
    run()
