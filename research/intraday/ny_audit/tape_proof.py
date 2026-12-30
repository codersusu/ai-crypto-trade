"""Independent, chronological fills from retained print slices.

Stores sufficient statistics for a replay of the marginal print, not a second
copy of the raw trades. Re-download against the source hashes to check order.
"""

import gc
import math
from bisect import bisect_left

import pandas as pd

from common import T, csv
from performance import decisions
from sim import when
from trade_replay import TradeMarket
from venue_market import Venue


def prefix(m, row):
    start = int(row.time_ms) - (int(row.time_ms) - when(0) - 500) % 60000
    minute = (start - 500 - when(0)) // 60000
    s, side = row.asset, int(row.side)
    if minute not in m.bytime[s]:
        m.request(s, minute, side)  # populate a retry window, ignore engine price
    ts, px, signed = m.bytime[s][minute]
    target = float(row.qty) * 100
    accumulated = value = 0.0
    count = 0
    high = 0.0
    low = math.inf
    first = None
    for j in range(bisect_left(ts, start), bisect_left(ts, start + 60000)):
        q = float(signed[j]) * side
        if q <= 0:
            continue
        p = float(px[j])
        high, low = max(p, high), min(p, low)
        count += 1
        if first is None:
            first = int(ts[j])
        residual = target - accumulated
        if residual <= q + 1e-10:
            assert residual > 0 and int(ts[j]) == int(row.time_ms), (row, ts[j], q)
            vwap = (value + residual * p) / target
            assert math.isclose(vwap, row.px, rel_tol=2e-10), (row, vwap)
            return dict(
                arrival_ms=start,
                first_ms=first,
                count=count,
                low=low,
                high=high,
                prior_qty=accumulated,
                prior_value=value,
                last_qty=q,
                last_price=p,
            )
        accumulated += q
        value += q * p
    raise AssertionError(("insufficient same-side volume", row, accumulated))


def inspect(venue):
    is_bn = venue == "binance"
    m = TradeMarket(decisions()) if is_bn else Venue(venue)
    name = "ticks" if is_bn else "dec_" + venue
    e = pd.read_csv(T / (name + "_events.csv.gz"))
    e = e[e.action.isin(["open", "close"])]
    audit = []
    for r in e.itertuples(index=False):
        audit.append(
            dict(
                venue=venue,
                selection="-" if is_bn else r.selection,
                period=r.period if is_bn else "dec",
                rule=r.rule,
                case=r.case,
                date=r.date,
                asset=r.asset,
                action=r.action,
                side=r.side,
                time_ms=r.time_ms,
                qty=r.qty,
                px=r.px,
                **prefix(m, r),
            )
        )
    print(venue, len(audit), flush=True)
    return audit


if __name__ == "__main__":
    proof = []
    for v in ("binance", "okx", "bitget", "gate"):
        proof.extend(inspect(v))
        gc.collect()
    csv(proof, "participation.csv.gz")
