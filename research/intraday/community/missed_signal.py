"""Ex-post trace of the sole signal lost at the 500 ms gate.

Keep the prior support, volume filter and opportunity fixed. The intermediate
arrivals are diagnostics only. No account is run on these hindsight times.
"""

import numpy as np
import pandas as pd
from bars import collapse
from field import A, clock_fit, read
from market import csv
from observed_rules import M, END, canonical, streams
from public_data import T


def run():
    # Resolve the example from both ledgers instead of hard-coding the minute.
    signals = pd.read_csv(T / "observed_signals.csv.gz")
    ids = ["symbol", "rule", "decision", "side"]
    z = signals.set_index(ids + ["stream"]).known.unstack()
    lost = z[z.early.isna()]
    assert len(lost) == 1 and z.native.notna().all()
    ((s, rule, end, side),) = lost.index
    assert rule == "RECLAIM" and side == 1

    def load(k):
        x = read(k, END)
        return x[x.s.eq(s)]

    clock = clock_fit(read("sync", END))
    tape = canonical(load("trade"), clock, END)
    items = streams(load("bar"), tape, clock, END)
    j = (end - A) // M - 1
    official = items["native"]
    assert official.key[j] == lost.native.iat[0]
    prev = []
    for src in items.values():
        p = collapse(src.x, 1)
        b = collapse(src.x, 15)
        prior = p.iloc[j - 1]
        support = b.low.shift().rolling(4).min().iloc[(j - 1) // 15]
        sell = p.volume - p.buy
        prev.append(
            [
                prior.low,
                support,
                sell.iat[j - 1],
                sell.iloc[j - 60 : j - 1].max(),
                prior.volume,
            ]
        )
    np.testing.assert_allclose(*prev, rtol=0, atol=1e-8)
    low, support, pressure, prior_max, volume = prev[0]
    assert low < support and pressure > prior_max
    q = tape[tape["T"].between(end - M, end - 1)]
    delay = int(official.key[j] - end)
    gates = {500, delay} | {
        int(t - end) for t in q.known if end + 500 < t < end + delay
    }
    rows = []
    for wait in sorted(gates):
        part = q[q.known <= end + wait]
        visible = wait >= delay
        o, c, v = (
            official.x[j, [0, 3, 4]]
            if visible
            else (part.p.iat[0], part.p.iat[-1], part.q.sum())
        )
        ok = c > o and c > support and v < volume
        rows.append(
            dict(
                symbol=s,
                rule=rule,
                decision=end,
                wait_ms=wait,
                official=int(visible),
                low_before=low,
                support=support,
                prior_peak_sell=prior_max,
                sell_before=pressure,
                volume_before=volume,
                open=o,
                close=c,
                volume=v,
                received=len(part),
                later=len(q) - len(part),
                latest_trade_ms=int(part["T"].iat[-1] - end),
                latest_published_ms=int(part.E.iat[-1] - end),
                condition=int(ok),
            )
        )
    np.testing.assert_allclose(
        [rows[0][f] for f in ("open", "close", "volume")],
        items["early"].x[j, [0, 3, 4]],
        rtol=0,
        atol=1e-8,
    )
    assert rows[0]["condition"] == 0 and rows[-1]["condition"] == 1
    csv(pd.DataFrame(rows), T / "observed_missed.csv")


if __name__ == "__main__":
    run()
