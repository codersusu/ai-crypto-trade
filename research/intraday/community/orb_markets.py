"""Independent venue-specific opening-range markets with an identical UTC origin."""

from __future__ import annotations

from datetime import date
import io
import json
import numpy as np
import pandas as pd

from orb_data import FIRST, BASE
from quotes import D0, D1, epoch_ms, sha, ROOT
from public_data import monthdays, spec, unpack, RAW
from market import Market, compare
from execution import grid, floors
from recipes import W
from bars import single
import tape
import bybit_data as by
import bybit_trades as bt

VENUES = ("USDC", "USDT", "Bybit")
WARM = FIRST - date.resolution * (W // 1440)


def bn_settlements(s, mark, tags, stop):
    kind = (
        (f"orb_{s}_*", f"{s}_rates_*")
        if s.endswith("USDC")
        else (f"{s}_history_rates_*",)
    )
    api = [
        v
        for k in kind
        for p in sorted(RAW.glob(k + ".json"))
        for v in json.loads(p.read_bytes())
    ]
    exact = pd.DataFrame(api)
    exact["calc_time"] = exact.fundingTime
    assert exact.symbol.eq(s).all()
    archives = pd.concat(
        [pd.read_csv(io.BytesIO(unpack(spec("fund", s, t)[0]))) for t in tags]
    )

    def relevant(r):
        return r[(r.calc_time >= epoch_ms(FIRST)) & (r.calc_time < epoch_ms(stop))]

    r = (
        relevant(archives)
        .merge(relevant(exact), on="calc_time", validate="1:1", how="outer")
        .sort_values("calc_time")
    )
    np.testing.assert_allclose(
        r.last_funding_rate, r.fundingRate.astype(float), atol=1e-12, rtol=0
    )
    return settlements(
        r.calc_time.to_numpy("i8"),
        r.last_funding_rate.to_numpy(float),
        pd.to_numeric(r.markPrice, errors="coerce").to_numpy(),
        mark,
    )


def settlements(times, rates, exact, mark):
    sec = (times - epoch_ms(FIRST)) // 1000
    j = sec // 60
    np.testing.assert_array_equal(j, np.arange(0, len(mark), 480))
    use = ~(exact > 0)
    price = np.where(use, mark[j, 0], exact)
    assert np.all(np.isfinite(price) & (price > 0))
    return pd.DataFrame(
        dict(
            fundingTime=times,
            sec=sec,
            rate=rates,
            px=price,
            proxy=use,
            hi=mark[j, 1],
            lo=mark[j, 2],
        )
    )


def wrapper(c, v, x, mark, rates, seconds):
    assert x.shape == (len(mark) + W, 9) and seconds.shape == (len(mark) * 60, 5)
    m = Market(c + "USDT", x, mark, rates, None, None, None, seconds, None)
    a = grid(m)
    if v == "Bybit":
        a[:, 2] = 5.0
    else:
        left = (FIRST - D0).days
        a[:, 2] = floors(m.symbol, left + m.days)[left * 1440 :]
    return m, a


def binance(c, v, stop):
    assert stop.day == 1 and stop <= D1 and FIRST < stop
    s = c + v
    tags = monthdays(BASE, stop)
    minutes = (stop - FIRST).days * 1440
    cut = (FIRST - BASE).days * 1440
    x = np.full((W + minutes, 9), np.nan)
    mark = np.empty((minutes, 4))
    seconds = np.empty((minutes * 60, 5), "i4")
    stats = []
    pos = 0
    for tag in tags:
        e = tape.stem(s, tag)
        digest = json.loads(e.with_suffix(".json").read_bytes())
        assert digest["parser"] == sha(ROOT / "tapescan.cpp")
        for ext, col in (("npz", "minute"), ("zst", "sec")):
            assert sha(e.with_suffix("." + ext)) == digest[col]
        k, kinfo = single("m1", s, tag)
        b, binfo = single("mark1", s, tag)
        trim = cut if pos == 0 else 0
        if pos == 0:
            x[W - 1] = k[trim - 1]
        with np.load(e.with_suffix(".npz")) as f:
            t = f["minute"][trim:]
        i = pos + len(t)
        x[W + pos : W + i] = k[trim:]
        mark[pos:i] = b[trim:]
        seconds[pos * 60 : i * 60] = tape.load(s, tag)[trim * 60 :]
        stats.append(
            dict(
                asset=c,
                venue=v,
                month=tag,
                bar_missing=int((~np.isfinite(k[trim:, 3])).sum()),
                mark_missing=int((~np.isfinite(b[trim:, 3])).sum()),
                bar_conflicts=kinfo["conflicting"],
                mark_conflicts=binfo["conflicting"],
                **compare(k[trim:], t),
            )
        )
        pos = i
    assert pos == minutes
    rates = bn_settlements(s, mark, tags, stop)
    return (*wrapper(c, v, x, mark, rates, seconds), pd.DataFrame(stats))


def bybit(c, stop):
    k = by.bars(c, "m1", stop)
    b = by.bars(c, "mark1", stop)[1440:]
    r = by.bars(c, "fund", stop)
    rates = settlements(r[:, 0].astype("i8"), r[:, 1], np.full(len(r), np.nan), b)
    ids = np.unique((bt.book(k).tickets[:, 0] // 1440).astype("i4"))
    sec = np.zeros((len(b) * 60, 5), "i4")
    stats = []
    for num in ids:
        d = FIRST + date.resolution * int(num)
        f = by.OUT / f"{c}_{d}"
        header = json.loads(f.with_suffix(".json").read_bytes())
        assert sha(f.with_suffix(".zst")) == header["digest"]
        assert sha(ROOT / "byscan.cpp") == header["parser"]
        m, x = bt.read(c, d)
        j = 1440 * (int(num) + 1)
        stats.append(bt.compare(c, d, m, k[j : j + 1440]))
        i = int(num) * 86400
        assert np.any(x[:, 0] > 0)
        sec[i : i + 86400] = x
    # Account uses 0.001 engine lots. A Bybit ETH engine unit is ten ETH.
    # This integer rescaling preserves quantity×price and the quote turnover cap.
    scale = price_scale(c, "Bybit")
    assert sec.max(axis=0)[:4].max() * float(scale) < np.iinfo("i4").max
    sec[:, :4] *= scale
    k[:, :4] *= scale
    b *= scale
    rates[["px", "hi", "lo"]] *= scale
    x = np.vstack((np.full((W - 1440, 9), np.nan), k))
    return (*wrapper(c, "Bybit", x, b, rates, sec), pd.DataFrame(stats))


def price_scale(c, v):
    return int(by.STEP[c] * 1000) if v == "Bybit" else 1


def load(c, v, stop=D1):
    if v == "Bybit":
        return bybit(c, stop)
    return binance(c, v, stop)
