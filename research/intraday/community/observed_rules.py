"""Prospective Dec 29 signals. Do not repair past decisions from a later REST bar."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from bars import collapse, ema
from field import A, correction, milliseconds
from live_rebuild import rebuild
from recipes import crossed, emit, trend_strength, pullback

M = 60_000
BEG = milliseconds("2026-12-29T14:45:00+00:00")
NY = milliseconds("2026-12-29T14:30:00+00:00")
CUTOFF = milliseconds("2026-12-30T02:00:00+00:00")
END = milliseconds("2026-12-30T06:15:00+00:00")
COLUMNS = ("o", "h", "l", "c", "v", "q", "n", "V", "Q")
assert A % (15 * M) == 0 and (END - A) == 1260 * M and BEG == NY + 15 * M


@dataclass
class Stream:
    x: np.ndarray
    key: np.ndarray
    via: np.ndarray


def observed(x, clock):
    """Previous probes only. Never let a shifted clock precede publication."""
    offset, _ = correction(clock, x.recv.to_numpy())
    return np.maximum(x.E.to_numpy(), np.ceil(x.recv.to_numpy() + offset))


def canonical(trades, clock, stop):
    t = trades[(trades["T"] >= A) & (trades["T"] < stop)].copy()
    t["known"] = np.maximum(t["T"].to_numpy(), observed(t, clock))
    t = (
        t.loc[np.isfinite(t.known)]
        .sort_values("recv", kind="stable")
        .drop_duplicates("a")
    )
    t = t.sort_values(["T", "a"], kind="stable")
    assert t["m"].isin([0, 1]).all() and (t.p > 0).all() and (t.q > 0).all()
    return t


def streams(bars, trades, clock, stop):
    assert (stop - A) % (M * 15) == 0
    opens = np.arange(A, stop, M)
    gates = opens + M
    bars = bars.sort_values("recv", kind="stable").drop_duplicates("open_ms").copy()
    bars["local"] = observed(bars, clock)
    refs = bars.set_index("open_ms").reindex(opens)
    x = refs[list(COLUMNS)].to_numpy(float)
    arrive = np.maximum(gates, refs.local.to_numpy())
    valid = np.isfinite(x).all(axis=1) & (arrive <= gates + 30_000)
    native = np.where(valid[:, None], x, np.nan)
    seal = np.maximum.accumulate(np.where(valid, arrive, gates + 30_000)).astype("i8")
    use = (arrive <= gates + 500) & valid
    which = (trades["T"].to_numpy("i8") - A) // M
    a = {k: trades[k].to_numpy() for k in ("p", "q", "m", "f", "l")}
    a["minute"] = which
    early = rebuild(a, len(opens), trades.known.to_numpy() <= gates[which] + 500)
    agg = np.column_stack([early[k] for k in COLUMNS])
    live = np.where(use[:, None], x, agg)
    okay = np.isfinite(live).all(axis=1)
    live[~okay] = np.nan
    assert (seal >= gates).all() and (seal <= gates + 30_000).all()
    return dict(
        native=Stream(native, seal, valid.astype(int)),
        early=Stream(live, gates + 500, np.select([use, okay], [1, 2], default=0)),
    )


def decisions(x, tick):
    """Replicate the frozen recipes, with the grid origin at A, not 2021."""
    assert len(x) % 15 == 0
    out = {}
    p = collapse(x, 1)
    b = collapse(x, 15)
    lo = p.low.rolling(5).min()
    span = p.high.rolling(5).max() - lo
    k = (100 * (p.close - lo) / span).mask(span == 0, 0.0)
    d = k.rolling(3).mean()
    long = (
        (p.open < ema(p.low, 5))
        & (trend_strength(p) > 30)
        & (k < 30)
        & (d < 30)
        & crossed(k, d)
    )
    close = (p.open >= ema(p.high, 5)) | crossed(k, 70) | crossed(d, 70)
    out["SCALP"] = emit(p, 1, long & ~close, close_l=close, kind=2, offset=0)
    support = np.repeat(b.low.shift().rolling(4).min().to_numpy(), 15)
    sell = p.volume - p.buy
    flush = (p.low < support) & (sell > sell.shift().rolling(59).max())
    back = (
        flush.shift(fill_value=False)
        & (p.close > np.r_[np.nan, support[:-1]])
        & (p.close > p.open)
        & (p.volume < p.volume.shift())
    )
    out["RECLAIM"] = emit(
        p, 1, back, sl=p.low.rolling(2).min() - tick, rr=1.5, offset=0
    )
    h = b.high.shift(2).rolling(20).max()
    low = b.low.shift(2).rolling(20).min()
    spike = b.volume.shift() > 3 * b.volume.shift(2).rolling(20).median()
    up = (
        spike
        & (b.low.shift() < low)
        & (b.low >= b.low.shift())
        & (b.close > low)
        & (b.close > b.open)
    )
    down = (
        spike
        & (b.high.shift() > h)
        & (b.high <= b.high.shift())
        & (b.close < h)
        & (b.close < b.open)
    )
    sl, ss = pullback(b, tick, 2)
    mid = (h + low) * 0.5
    out["SPIKE"] = emit(b, 15, up, down, sl=sl, ss=ss, tl=mid, ts=mid, offset=0)
    j = (NY - A) // (15 * M)
    selected = np.zeros(len(b), bool)
    stop = np.zeros(len(b))
    if j < len(b):
        top = b.high.iat[j]
        floor = b.low.iat[j]
        selected = (
            (b.index > j)
            & (b.index <= j + 8)
            & (b.open <= top)
            & (b.close > top)
            & (floor > 0)
        )
        stop[j + 1 : j + 9] = floor
    out["NY_ORB"] = emit(b, 15, selected, sl=stop, rr=1.5, offset=0)
    return out


def applications(stream, name, tick, begin=BEG, cut=CUTOFF):
    rules = decisions(stream.x, tick)
    r = rules[name]
    minute = r.tickets[:, 0].astype("i8")
    end = A + minute * M
    sel = (end >= begin) & (end < cut)
    orders = []
    for i in np.flatnonzero(sel):
        j = minute[i] - 1
        _, side, sl, tp, _, reward, kind = r.tickets[i]
        t = dict(
            decision=int(end[i]),
            known=int(stream.key[j]),
            source=int(stream.via[j]),
            close=stream.x[j, 3],
            turn=stream.x[j, 5],
            side=int(side),
            stop=sl,
            target=tp,
            reward=reward,
            kind=int(kind),
        )
        assert t["source"] and t["known"] >= t["decision"] and t["turn"] > 0
        orders.append(t)
    exit_minute = r.long_close
    exits = A + exit_minute.astype("i8") * M
    return orders, exits, stream.key[exit_minute - 1]


def signal_difference(orders, base):
    raw = {(o["decision"], o["side"]) for o in orders}
    original = {(o["decision"], o["side"]) for o in base}
    return dict(
        signals=len(orders),
        official=sum(o["source"] == 1 for o in orders),
        synthetic=sum(o["source"] == 2 for o in orders),
        same_signal=len(raw & original),
        extra=len(raw - original),
        lost=len(original - raw),
    )
