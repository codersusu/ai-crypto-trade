"""Convert official archives to dense UTC grids. Never forward fill a print."""

from __future__ import annotations

import io
from datetime import date
import numpy as np
import pandas as pd
from public_data import spec, unpack, funding, tags, D0, SPOT_WARM, WARM, COLS
from positioning import parse


def period(tag):
    return pd.Period(tag, freq="D" if len(tag) == 10 else "M")


def single(kind, s, tag, *, repair=True):
    info = period(tag)
    origin = info.start_time.value // 1000000
    n = (info.end_time.value + 1 - info.start_time.value) // 60_000_000_000
    ticks = 1000 if kind == "spot" and tag >= "2025-01" else 1
    raw = unpack(spec(kind, s, tag)[0])
    x = pd.read_csv(
        io.BytesIO(raw),
        header=None,
        skiprows=int(not raw[:1].isdigit()),
        usecols=range(11),
    )
    cnt = len(x)
    backward = int((x[0].diff() < 0).sum())
    x = x.drop_duplicates()
    dupe = x[0].duplicated(keep=False)
    y = x.loc[~dupe]
    slots, rem = np.divmod(
        y[0].to_numpy(dtype=np.int64) - origin * ticks, 60_000 * ticks
    )
    assert ((rem == 0) & (slots >= 0) & (slots < n)).all(), (kind, s, tag)
    ok = (y[6] - y[0] + 1).to_numpy() == 60_000 * ticks
    a = y[[1, 2, 3, 4, 5, 7, 8, 9, 10]].to_numpy(dtype=float)
    o, h, low, c, v, q, k, b, bq = a.T
    ok &= (
        np.isfinite(a[:, :4]).all(1)
        & (low > 0)
        & (h >= o)
        & (h >= c)
        & (low <= o)
        & (low <= c)
    )
    if kind != "mark1":
        ok &= np.isfinite(a).all(1) & (a[:, 4:] >= 0).all(1)
        ok &= (
            (b <= v + 1e-7)
            & (bq <= q + 1e-5)
            & ((v == 0) == (q == 0))
            & ((k == 0) == (v == 0))
        )
    dim = 4 if kind == "mark1" else 9
    z = np.full((n, dim), np.nan)
    z[slots[ok]] = a[ok, :dim]
    stats = dict(
        kind=kind,
        symbol=s,
        tag=tag,
        unit="us" if ticks == 1000 else "ms",
        expected=n,
        records=cnt,
        duplicates=cnt - len(x),
        reverse=backward,
        conflicting=int(dupe.sum()),
        invalid=int((~ok).sum()),
        missing=int(n - ok.sum()),
        empty=int(((v == 0) & ok).sum()) if dim == 9 else 0,
    )
    if (
        repair
        and kind == "mark1"
        and len(tag) == 7
        and tag <= "2026-11"
        and s in ("BTCUSDT", "ETHUSDT", "BTCUSDC", "ETHUSDC")
    ):
        from mark_recovery import augment

        stats["recovered"] = augment(s, tag, z) if stats["missing"] else 0
        stats["unresolved"] = stats["missing"] - stats["recovered"]
    return z, stats


def begin(kind):
    return {"m1": WARM, "spot": SPOT_WARM}.get(kind, D0)


def minute(s, kind="m1", extra=False, stop=None):
    """Data from begin(kind) through stop (exclusive), including warm-up."""
    parts, stats = [], []
    for tag in tags(kind) + (tags(kind, True) if extra else []):
        if stop and period(tag).start_time.date() >= stop:
            break
        a, row = single(kind, s, tag)
        parts.append(a)
        stats.append(row)
    x = np.concatenate(parts)
    if stop:
        x = x[: (stop - begin(kind)).days * 1440]
    return x, stats


def oi(s, days, extra=False):
    """Snapshotted interest at each 5min timestamp, gaps and conflicts stay NaN."""
    z = np.full(days * 288, np.nan)
    audit = []
    for tag in tags("oi") + (tags("oi", True) if extra else []):
        k = (date.fromisoformat(tag) - D0).days
        if k >= days:
            break
        f, _ = spec("oi", s, tag)
        x, m = parse(unpack(f) if f.exists() else b"", tag, s)
        z[288 * k : 288 * (k + 1)] = x
        audit.append(dict(symbol=s, tag=tag, **m))
    return z, audit


def rates(s, marks, extra=False):
    """API exact millisecond timestamps. Mark at the start of settlement minute if absent."""
    x = pd.concat(
        [funding(s, e) for e in ([False, True] if extra else [False])],
        ignore_index=True,
    )
    if "last_funding_rate" in x:
        compare = x.archive_status != "not_available"
        assert x.loc[compare, "archive_status"].eq("both").all()
        assert np.allclose(
            x.loc[compare, "last_funding_rate"],
            x.loc[compare, "rate"],
            atol=1e-12,
            rtol=0,
        )
    x = x.loc[x.sec < len(marks) * 60].copy()
    i = x.sec.to_numpy(dtype=np.int64) // 60
    assert (i >= 0).all() and (np.diff(i) > 0).all()
    x["proxy"] = x.api_mark.isna() | (x.api_mark <= 0)
    x["px"] = np.where(x.proxy, marks[i, 0], x.api_mark)
    x["hi"] = marks[i, 1]
    x["lo"] = marks[i, 2]
    x["minute_mark"] = marks[i, 0]
    x["late_ms"] = x.fundingTime % 60000
    assert np.isfinite(x.px).all() and x.px.gt(0).all(), x[x.px.isna()].head()
    return x


def collapse(x, n):
    """Bars indexed by completed intervals, with the last input minute included."""
    assert len(x) % n == 0 and x.shape[1] == 9
    if n == 1:
        return pd.DataFrame(x, columns=COLS, copy=False)
    a = x.reshape(-1, n, 9)
    z = np.empty((len(a), 9))
    z[:, 0], z[:, 3] = a[:, 0, 0], a[:, -1, 3]
    z[:, 1] = a[:, :, 1].max(1)
    z[:, 2] = a[:, :, 2].min(1)
    z[:, 4:] = a[:, :, 4:].sum(1)
    # A missing constituent invalidates the interval. A published empty bar
    # contributes no volume and cannot itself be an execution price.
    z[~np.isfinite(z[:, 1])] = np.nan
    return pd.DataFrame(z, columns=COLS)


def ema(a, n):
    return (
        a.ewm(span=n, min_periods=n, adjust=False, ignore_na=True)
        .mean()
        .where(a.notna())
    )


def prev_cross(a, b, up=True):
    gap = a - b
    return (gap.shift(1) <= 0) & (gap > 0) if up else (gap.shift(1) >= 0) & (gap < 0)


def ema3(a):
    c = a.close
    fast, slow, trend = (ema(c, n) for n in (34, 120, 200))
    buy = prev_cross(c, fast) & (fast > slow) & (c > trend)
    sell = prev_cross(fast, slow, False) | (c < trend)
    return buy, sell
