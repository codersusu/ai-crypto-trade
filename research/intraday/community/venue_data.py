"""Comparable local records for BTC/ETH linear perpetuals Jan-Nov 2026.

Month and day data are read only from the public acquisition scripts.
The entry grid includes W minutes for warm-up. No prices are carried into
the executable tape. For Bitfinex only, a no-trade bar may carry a past
close to calculate an indicator, never a future price or an execution.
"""

from __future__ import annotations

import io
import json
from datetime import date
import numpy as np
import pandas as pd
import exchange_calendars as xc
import zstandard as zstd

from public_data import D0, D1, ROOT, RAW, SRC, T, monthdays, spec, unpack
from quotes import cal, sha, epoch_ms
from bars import single, collapse, parse
from bfarchive import COINS, START, JAN, blocks, paths
from recipes import W, area, emit, all_signals
from execution import floors, grid
from market import Market, compare, csv
import tape

N = (D1 - JAN).days
HALF = (date(2026, 7, 1) - JAN).days
MONTHS = monthdays(JAN, D1)
MIN = N * 1440
DAY = 86400
EPOCH = epoch_ms(JAN)
DAYS = (D1 - D0).days
VENUES = ("USDT", "USDC", "Bitfinex")
FEES = dict(USDT=5.0, USDC=4.0, Bitfinex=0.0)
assert (JAN - START).days * 1440 == W and N == 334 and HALF == 181


def schedule(b, warm):
    """Same NYSE trigger as recipes.new_york, with the shifted warm-up origin."""
    sessions = xc.get_calendar("XNYS", start=str(warm), end="2026-12-31").schedule
    stamp = pd.Timestamp(warm).tz_localize("UTC")
    starts = ((sessions.open - stamp) // pd.Timedelta(minutes=15)).to_numpy()
    idx = np.arange(len(b))
    at = np.searchsorted(starts, idx, side="right") - 1
    selected = starts[np.maximum(0, at)]
    ok = (at >= 0) & (selected >= 0) & (idx > selected) & (idx - selected <= 8)
    i = np.clip(selected, 0, len(b) - 1)
    top = b.high.to_numpy()[i]
    sl = b.low.to_numpy()[i]
    signal = ok & (b.open.to_numpy() <= top) & (b.close.to_numpy() > top) & (sl > 0)
    return emit(b, 15, signal, sl=sl, rr=1.5)


def generate(m):
    # The archived 2021 research code stays unchanged. Calendar-dependent
    # indices are explicitly rebuilt here from the 2025 warm-up origin.
    events = all_signals(m.symbol, m.bars, m.interest, m.moments, m.profile)
    events["NY_ORB"] = schedule(collapse(m.bars, 15), START)
    return events


def venue_grid(m, venue):
    g = grid(m)
    g[:, 2] = 0.0 if venue == "Bitfinex" else floors(m.symbol, DAYS)[-len(g) :]
    return g


def profiles(t, hist):
    prices = np.full((N, 2), np.nan)
    for i, b in enumerate(t.reshape(N, 1440, -1)):
        used = b[:, 4] > 0
        if not used.any() or (b.shape[1] == 14 and b[:, 13].any()):
            continue
        prices[i] = area(hist[i], b[used, 2].min(), b[used, 1].max())
    return prices


def bn_rates(sym, mark):
    suffix = "_history_rates_" if sym.endswith("USDT") else "_rates_"
    records = []
    for f in sorted(RAW.glob(sym + suffix + "*.json")):
        records.extend(json.loads(f.read_bytes()))
    api = pd.DataFrame(records).sort_values("fundingTime")
    api = api.loc[(api.fundingTime >= EPOCH) & (api.fundingTime < epoch_ms(D1))].copy()
    assert api.symbol.eq(sym).all() and api.fundingTime.is_unique
    archive = pd.concat(
        [pd.read_csv(io.BytesIO(unpack(spec("fund", sym, tag)[0]))) for tag in MONTHS],
        ignore_index=True,
    )
    y = api.merge(
        archive,
        left_on="fundingTime",
        right_on="calc_time",
        validate="1:1",
        how="outer",
    ).sort_values("fundingTime")
    assert len(y) == N * 3
    y["sec"] = (y.fundingTime - EPOCH) // 1000
    np.testing.assert_array_equal(y.sec.to_numpy() // 60, np.arange(0, MIN, 480))
    y["rate"] = y.fundingRate.astype(float)
    np.testing.assert_allclose(y.rate, y.last_funding_rate, rtol=0, atol=1.0e-12)
    start = y.sec.to_numpy(dtype="i8") // 60
    exact = pd.to_numeric(y.markPrice, errors="coerce")
    y["proxy"] = ~(exact > 0)
    y["px"] = np.where(y.proxy, mark[start, 0], exact)
    y["hi"] = mark[start, 1]
    y["lo"] = mark[start, 2]
    assert y.px.gt(0.0).all()
    return y["fundingTime sec rate px proxy hi lo".split()].reset_index(drop=True)


def bn_oi(s):
    out = []
    rows = []
    for d in cal(JAN, D1):
        tag = str(d)
        f = spec("oi", s, tag)[0]
        x, rec = parse(unpack(f) if f.exists() else b"", tag, s)
        rows.append(dict(symbol=s, tag=tag, **rec))
        out.append(x)
    return np.concatenate(out), rows


def bn_bars(s, kind):
    group = monthdays(START, D1) if kind == "m1" else MONTHS
    result = [single(kind, s, tag) for tag in group]
    return np.concatenate([a for a, _ in result]), [b for _, b in result]


def binance(c, venue, publish):
    s = c + venue
    x, bars = bn_bars(s, "m1")
    mark, marks = bn_bars(s, "mark1")
    fund = bn_rates(s, mark)
    oi, logs = bn_oi(s)
    stats = []
    sec = np.empty((MIN * 60, 5), dtype="i4")
    flows = []
    hist = []
    pos = 0
    for tag in MONTHS:
        root = tape.stem(s, tag)
        check = json.loads(root.with_suffix(".json").read_text())
        assert check["parser"] == sha(ROOT / "tapescan.cpp")
        for ext, col in (("npz", "minute"), ("zst", "sec")):
            assert sha(root.with_suffix("." + ext)) == check[col]
        with np.load(root.with_suffix(".npz")) as parts:
            t = parts["minute"]
            flows.append(t)
            hist.append(parts["histogram"])
        k = pos + len(t)
        a = tape.load(s, tag)
        sec[pos * 60 : k * 60] = a
        stats.append(
            dict(
                symbol=s,
                tag=tag,
                seconds=len(a),
                occupied=(a[:, 0] > 0).sum(),
                **compare(x[W + pos : W + k], t),
            )
        )
        pos = k
    assert pos == MIN and len(oi) == MIN // 5 and len(x) == MIN + W
    z = np.concatenate(flows)
    profile = profiles(z, np.concatenate(hist))
    moments = z[:, [4, 5, 10]]
    moments[z[:, 13] > 0] = np.nan
    if publish:
        name = "venue_" + s.lower() + "_"
        for label, table in (
            ("bars", bars + marks),
            ("precision", stats),
            ("oi", logs),
            ("funding", fund),
        ):
            csv(pd.DataFrame(table), T / (name + label + ".csv.gz"))
    return Market(c + "USDT", x, mark, fund, oi, moments, profile, sec, None)


def read_bf(c, k):
    for d, end in blocks(k):
        meta, data, snap = paths(k, c, d)
        v = json.loads(meta.read_text())
        assert (
            v["symbol"] == c
            and v["kind"] == k
            and v["day"] == str(d)
            and v["until"] == str(end)
        )
        assert v["data"] == sha(data)
        assert v["pages"] == len(v["sources"]) and v["rows"] == sum(
            m["used"] for m in v["sources"]
        )
        if k == "tape":
            assert v["tape"] == sha(snap)
        yield v, data, snap


def bf_array(c, k):
    output = []
    for _, data, _ in read_bf(c, k):
        with np.load(data) as f:
            output.append(f["data"])
    return np.concatenate(output)


def candles(a, length, origin):
    t = (a[:, 0].astype("i8") - origin) // 60000
    assert (
        (a[:, 0] % 60000 == 0).all()
        and (np.diff(t) > 0).all()
        and t.min() >= 0
        and t.max() < length
    )
    x = np.full((length, 5), np.nan)
    x[t] = a[:, [1, 3, 4, 2, 5]]
    assert np.isfinite(x[t]).all() and (x[t, 4] >= 0).all()
    return x


def bf_x(candle, minute):
    warm = candle[:W]
    x = np.full((len(candle), 9), np.nan)
    x[:W, :5] = warm
    # No exact quote or aggressor volume before the January boundary.
    x[:W, 5] = warm[:, 2] * warm[:, 4]
    x[W:] = minute[:, :9]
    no_trade = ~(x[:, 4] > 0)
    x[no_trade, :4] = np.nan
    prev = pd.Series(x[:, 3]).ffill().to_numpy()
    x[no_trade, :4] = prev[no_trade, None]
    x[no_trade, 4:] = 0.0
    assert len(x) == W + len(minute)
    return x


def reconcile(c, v, a):
    live = (v[:, 4] > 0) & (a[:, 4] > 0)
    diff = np.abs(v[live, :5] - a[live, :5])
    return dict(
        asset=c,
        minutes=len(v),
        both=int(live.sum()),
        only_trades=int(((v[:, 4] > 0) & ~live).sum()),
        only_api=int(((a[:, 4] > 0) & ~live).sum()),
        no_trades=int((v[:, 4] == 0).sum()),
        **{
            k: int((diff[:, i] > 1.0e-7).sum())
            for i, k in enumerate(["open", "high", "low", "close", "volume"])
        },
        max_close_bp=np.max(diff[:, 3] / v[live, 3]) * 1e4 if live.any() else np.nan,
        close_over1=np.sum(diff[:, 3] / v[live, 3] > 1.0e-4),
        volume_diff=np.nansum(a[:, 4]) - v[:, 4].sum(),
    )


def state_inputs(x, days=N):
    # Status clocks may be uneven. Drop conflicting timestamps instead
    # of silently selecting the more recent value.
    f = pd.DataFrame(x).drop_duplicates()
    dupe = f[0].duplicated(keep=False)
    m = f.loc[~dupe].sort_values(0).to_numpy()
    minute_count = days * 1440
    assert np.isfinite(m[:, 0]).all()
    stamp = m[:, 0].astype("i8")
    assert (
        (np.diff(stamp) > 0).all()
        and stamp.min() >= EPOCH
        and stamp.max() < EPOCH + days * DAY * 1000
    )
    assert m.shape[1] == 10
    k = (stamp - EPOCH) // 60000
    marks = np.full((minute_count, 4), np.nan)
    valid = m[:, 6] > 0
    val = m[valid, 6]
    code, first = np.unique(k[valid], return_index=True)
    marks[code, 0] = val[first]
    marks[code, 1] = np.maximum.reduceat(val, first)
    marks[code, 2] = np.minimum.reduceat(val, first)
    marks[code, 3] = val[np.r_[first[1:] - 1, len(val) - 1]]
    # Only use a timestamped status at or before each 5-minute boundary.
    # recipes.daily_open applies an additional 15-minute lag.
    slots = np.arange(0, minute_count, 5) * 60000 + EPOCH
    j = stamp.searchsorted(slots, side="right") - 1
    known = (j >= 0) & (slots - stamp[j] <= 300000) & (m[j, 7] > 0)
    oi = np.where(known, m[j, 7], np.nan)
    rows = []
    for sec in range(8 * 3600, days * DAY, 8 * 3600):
        at = EPOCH + sec * 1000
        left, right = stamp.searchsorted([at - 28_800_000, at])
        end = stamp.searchsorted(at + 28_800_000)
        before = m[left:right]
        after = m[right:end]
        before = before[
            (before[:, 3] == at) & np.isfinite(before[:, 5]) & (before[:, 6] > 0)
        ]
        after = after[(after[:, 3] == at + 28_800_000) & np.isfinite(after[:, 5])]
        if not len(before):
            raise ValueError(f"unobserved funding for {at}")
        z = before[-1]
        r = after[0] if len(after) else np.full(m.shape[1], np.nan)
        vals = np.asarray([z[6], z[1], z[2], r[6]], float)
        vals = vals[vals > 0]
        rows.append(
            dict(
                fundingTime=at,
                sec=sec,
                rate=z[5],
                px=z[6],
                hi=vals.max(),
                lo=vals.min(),
                proxy=True,
                age_ms=at - z[0],
                updates=len(before),
                current_count=len(np.unique(before[:, 5])),
                after_rate=r[5],
                after_ms=r[0] - at,
                derivative=z[1],
                index_px=z[2],
                accrued=z[4],
                threshold=z[8],
                cap=z[9],
            )
        )
    fund = pd.DataFrame(rows)
    assert (
        len(fund) == days * 3 - 1 and fund.px.gt(0.0).all() and fund.age_ms.gt(0).all()
    )
    quality = dict(
        status=len(x),
        duplicates=len(x) - len(f),
        conflicts=int(dupe.sum()),
        max_gap_s=np.diff(stamp).max() / 1000,
        mark_minutes=len(code),
        mark_missing=minute_count - len(code),
        interest_known=known.sum(),
        interest_grid=len(j),
        rate_events=len(fund),
        late_5min=(fund.age_ms > 300000).sum(),
        changing=(fund.current_count > 1).sum(),
        max_age_s=fund.age_ms.max() / 1000,
    )
    return marks, oi, fund, quality


def bitfinex(c, publish):
    bars = candles(bf_array(c, "bars"), MIN + W, epoch_ms(START))
    mark, oi, fund, status = state_inputs(bf_array(c, "state"))
    seconds = np.empty((MIN * 60, 5), dtype="i4")
    history = []
    h = []
    summary = []
    pos = 0
    for v, path, snap in read_bf(c, "tape"):
        with np.load(path) as a:
            minute = a["minute"]
            h.append(a["profile"])
        history.append(minute)
        end = pos + len(minute)
        s = tape.restore(zstd.ZstdDecompressor().decompress(snap.read_bytes()))
        seconds[pos * 60 : end * 60] = s
        summary.append(
            dict(
                day=v["day"],
                records=v["rows"],
                seconds=len(s),
                occupied=(s[:, 0] > 0).sum(),
                **reconcile(c, minute, bars[W + pos : W + end]),
            )
        )
        pos = end
    assert pos == MIN
    m = np.concatenate(history)
    x = bf_x(bars, m)
    moments = m[:, [4, 5, 9]]
    profile = profiles(m, np.concatenate(h))
    if publish:
        name = "venue_" + c.lower() + "bf_"
        csv(pd.DataFrame(summary), T / (name + "precision.csv"))
        csv(pd.DataFrame([status]), T / (name + "quality.csv"))
        csv(fund, T / (name + "funding.csv.gz"))
        receipts = []
        files = []
        for k in ("tape", "bars", "state"):
            for v, _, _ in read_bf(c, k):
                receipts.extend(v.pop("sources"))
                files.append(v)
        csv(pd.DataFrame(files), SRC / (name + "batches.csv.gz"))
        csv(pd.DataFrame(receipts), SRC / (name + "sources.csv.gz"))
    return Market(c + "USDT", x, mark, fund, oi, moments, profile, seconds, None)


def load(c, venue, publish=False):
    assert c in COINS and venue in VENUES
    m = bitfinex(c, publish) if venue == "Bitfinex" else binance(c, venue, publish)
    assert m.days == N and m.bars.shape == (W + MIN, 9)
    assert m.seconds.shape == (MIN * 60, 5)
    assert m.marks.shape == (MIN, 4)
    assert (m.rates.sec.diff().iloc[1:] > 0).all()
    return m


def conversions():
    # Report a separate valuation for a spot conversion in either direction.
    # It holds a fixed 1,000 USDC research account and scales its final
    # balance proportionally. It does not recompute rounding for the FX leg.
    out = []
    for tag in ("2025-12", "2026-06", "2026-11"):
        f, url = spec("spot", "USDCUSDT", tag)
        digest = sha(f)
        assert f.with_suffix(".CHECKSUM").read_text().split()[0] == digest
        x, rec = single("spot", "USDCUSDT", tag)
        j = np.flatnonzero(x[:, 4] > 0)[-1]
        out.append(
            {
                **rec,
                "url": url,
                "sha256": digest,
                "price": x[j, 3],
                "lag_minutes": len(x) - 1 - j,
            }
        )
    tab = pd.DataFrame(out)
    csv(tab, SRC / "stablecoin.csv")
    a, b, c = tab.price
    haircut = (1.0 - 0.0011) / (1.0 + 0.0011)
    return dict(year=c / a * haircut, h1=b / a * haircut, h2=c / b * haircut)
