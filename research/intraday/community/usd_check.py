"""Reproduce the observed rule across public BTC/USD venues without parameter selection."""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
import time
import urllib.error
import urllib.request
import numpy as np
import pandas as pd

from bars import collapse, minute, ema3
from public_data import D1, SPOT_WARM, CACHE, SRC, T, epoch_ms, sha
from spot import intervals, STEP

LEFT = epoch_ms(SPOT_WARM) // 1000
RIGHT = epoch_ms(D1) // 1000
MARKETS = {"Coinbase": 12, "Bitstamp": 40, "Bitfinex": 180}
HERE = CACHE / "usd"


def iso(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def link(venue, lhs, rhs):
    if venue == "Coinbase":
        return (
            "https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=3600"
            + f"&start={iso(lhs)}&end={iso(rhs - 3600)}"
        )
    if venue == "Bitstamp":
        return (
            "https://www.bitstamp.net/api/v2/ohlc/btcusd/?step=3600"
            + f"&limit={(rhs - lhs) // 3600}&start={lhs}&end={rhs - 3600}"
        )
    assert venue == "Bitfinex"
    return (
        "https://api-pub.bitfinex.com/v2/candles/trade:1h:tBTCUSD/hist"
        + f"?start={lhs * 1000}&end={(rhs - 3600) * 1000}&limit={(rhs - lhs) // 3600}&sort=1"
    )


def decode(venue, z):
    if venue == "Bitstamp":
        rows = z["data"]["ohlc"]
        return np.array(
            [
                [r[k] for k in ("timestamp", "open", "high", "low", "close", "volume")]
                for r in rows
            ],
            dtype=float,
        )
    a = np.asarray(z, dtype=float)
    assert a.ndim == 2 and a.shape[1] == 6
    if venue == "Coinbase":
        return a[:, [0, 3, 2, 1, 4, 5]]
    a[:, 0] /= 1000
    return a[:, [0, 1, 3, 4, 2, 5]]


def venue_data(venue, src):
    n = (RIGHT - LEFT) // 3600
    z = np.full((n, 9), np.nan)
    conflict = np.zeros(n, dtype=bool)
    step = MARKETS[venue] * 86400
    for i, t in enumerate(range(LEFT, RIGHT, step)):
        t1 = min(RIGHT, t + step)
        url = link(venue, t, t1)
        p = HERE / f"{venue}_{t}.json.gz"
        if not p.exists():
            for trial in range(5):
                try:
                    req = urllib.request.Request(
                        url,
                        headers={
                            "User-Agent": "AITradeLab/1.0 (public market data study; +https://github.com/codersusu/ai-trade-lab)"
                        },
                    )
                    with urllib.request.urlopen(req, timeout=40) as f:
                        data = f.read()
                    a = decode(venue, json.loads(data))
                    assert len(a) > 0
                    p.write_bytes(gzip.compress(data, mtime=0))
                    break
                except (ValueError, KeyError, OSError, AssertionError) as e:
                    if trial == 4 or getattr(e, "code", None) in (403, 451):
                        raise
                    time.sleep(
                        int(
                            getattr(e, "headers", None).get(
                                "Retry-After", 2 ** (trial + 1)
                            )
                        )
                        if getattr(e, "headers", None)
                        else 2 ** (trial + 1)
                    )
            time.sleep(0.65)
        a = decode(venue, json.loads(gzip.decompress(p.read_bytes())))
        keep = (a[:, 0] >= t) & (a[:, 0] < t1)
        if i % 50 == 0:
            print(venue, i, iso(t), int(keep.sum()), flush=True)
        a0 = a[keep]
        ident = (a0[:, 0].astype(int) - LEFT) // 3600
        assert np.all(a0[:, 0] == ident * 3600 + LEFT)
        invalid = 0
        for j, r in zip(ident, a0[:, 1:]):
            o, h, lo, c, v = r
            if not (
                np.isfinite(r).all()
                and h >= max(o, c)
                and 0 < lo <= min(o, c)
                and v >= 0
            ):
                invalid += 1
                continue
            if np.isfinite(z[j, 0]) and not np.array_equal(z[j, :5], r):
                conflict[j] = True
            z[j, :5] = r
        src.append(
            dict(
                venue=venue,
                from_s=t,
                through_s=t1 - 3600,
                sha256_gzip=sha(p),
                expected=(t1 - t) // 3600,
                returned=len(a),
                used=int(keep.sum()),
                invalid=invalid,
                url=url,
            )
        )
    z[conflict] = np.nan
    print(
        venue,
        "missing",
        np.isnan(z[:, 0]).sum(),
        "conflicts",
        int(conflict.sum()),
        flush=True,
    )
    return z


def signals(x, offset):
    n = (len(x) - offset) // 3
    a = collapse(x[offset : offset + 3 * n], 3)
    buy, sell = ema3(a)
    return tuple(
        (np.flatnonzero(b & a.volume.gt(0)) + 1) * 3 + offset for b in (buy, sell)
    )


def account(x, buy, sell, start, stop, bps):
    cash = 1000.0
    minutes = []
    net = []
    peak = cash
    dd = 0
    last = start
    days = (stop - start) / 24
    active = np.flatnonzero(
        (x[:, 4] > 0) & (np.arange(len(x)) >= start) & (np.arange(len(x)) < stop)
    )
    fee = bps / 10000
    for decision in buy[(buy >= start) & (buy < stop)]:
        if decision < last:
            continue
        pos = active.searchsorted(decision)
        if pos >= len(active) - 1:
            break
        t0 = active[pos]
        k = sell.searchsorted(t0, side="right")
        if k < len(sell) and sell[k] < stop - 1:
            t1 = active[min(active.searchsorted(sell[k]), len(active) - 1)]
        else:
            t1 = active[-1]
        assert start <= decision <= t0 < t1 < stop
        p, q = x[t0, 0], x[t1, 0]
        qty = STEP * int(0.75 * cash / x[decision - 1, 3] / STEP)
        prev = cash
        cash -= qty * p * (1 + fee)
        assert cash >= 0
        last = t1 + 1
        path = cash + qty * x[t0:t1, 3]
        path = path[np.isfinite(path)]
        cash += qty * q * (1 - fee)
        v = np.r_[path, cash]
        peaks = np.maximum.accumulate(np.r_[peak, v])[1:]
        dd = max(dd, (1 - v / peaks).max())
        peak = peaks[-1]
        net.append(cash - prev)
        minutes.append(t1 - t0)
    net = np.asarray(net)
    loss = abs(net[net < 0].sum())
    return dict(
        trades=len(net),
        cash=cash,
        total=cash / 1000 - 1,
        cagr=(cash / 1000) ** (365 / days) - 1 if days >= 365 else np.nan,
        win=(net > 0).mean() if len(net) else np.nan,
        pf=net[net > 0].sum() / loss if loss else np.nan,
        median_hours=np.median(minutes) if minutes else np.nan,
        hourly_dd=dd,
    )


def run():
    HERE.mkdir(exist_ok=True, parents=True)
    rows = []
    src = []
    for venue in [*MARKETS, "BinanceUSDT"]:
        if venue == "BinanceUSDT":
            m, _ = minute("BTCUSDT", "spot")
            x = collapse(m, 60).to_numpy()
            del m
        else:
            x = venue_data(venue, src)
        for offset in range(3):
            buy, sell = signals(x, offset)
            for period in ("posted", "published", "whole", "late"):
                a, b = intervals(False)[period]
                start, stop = ((dt - SPOT_WARM).days * 24 for dt in (a, b))
                for bps in (10, 30, 60):
                    res = account(x, buy, sell, start, stop, bps)
                    rows.append(
                        dict(
                            venue=venue,
                            hour_offset=offset,
                            period=period,
                            bps=bps,
                            missing=int(np.isnan(x[start:stop, 0]).sum()),
                            zero=int((x[start:stop, 4] == 0).sum()),
                            **res,
                        )
                    )
    table = pd.DataFrame(rows)
    check = table.query(
        "venue=='BinanceUSDT' and hour_offset==0 and bps==10"
    ).set_index("period")
    base = (
        pd.read_csv(T / "spot.csv")
        .query("rule=='EMA3' and scenario=='chart'")
        .set_index("period")
    )
    assert check.trades.eq(base.loc[check.index].trades).all()
    table.to_csv(T / "usd.csv", index=False, float_format="%.11g")
    pd.DataFrame(src).to_csv(SRC / "usd.csv", index=False)


if __name__ == "__main__":
    run()
