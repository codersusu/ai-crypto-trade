"""One-way export of lagged membership and public opening observations.
Requires the verified frozen intraday caches. No strategy input or output here.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from base import CAL, HERE, OUT, SRC, TRADE_DAYS, N, digest, frame, save

IR = HERE.parent
sys.path.insert(0, str(IR))
import notices  # noqa: E402
import panel as bars  # noqa: E402
from archive import ADMIT, universe  # noqa: E402

DST = IR / "ny_audit" / "tables"
ARRAYS = {"direct", "minute", "mark", "fund", "flow", "step", "conflict"}


def verify():
    hashes = {
        IR / p: h
        for h, p in (
            s.split() for s in (IR / "tables/arrays.sha256").read_text().splitlines()
        )
        if Path(p).stem in ARRAYS
    }
    assert len(hashes) == len(ARRAYS)
    files = []
    paths = list(hashes) + [
        ADMIT,
        IR / "sources/closures.csv",
        IR / "sources/macro.csv",
        DST / "disputes.csv.gz",
        DST / "calendar.csv.gz",
    ]
    for p in paths:
        h = digest(p)
        if p in hashes:
            assert h == hashes[p], p
        files.append([str(p.relative_to(IR.parents[1])), p.stat().st_size, h])
    save(
        pd.DataFrame(files, columns=["repository_path", "bytes", "sha256"]),
        SRC / "inputs.csv",
    )


from pathlib import Path  # noqa: E402


def tape():
    """Private copy-on-write. Do not repair non-empty candles by averaging archives."""
    x = frame(DST / "disputes.csv.gz")
    z, _ = bars.calendar()
    m = bars.panel("minute", "c")
    patch = []
    for a in x[(x.k_v == 0) & (x.trades_v > 0)].itertuples():
        r = z.index[(z.symbol == "ETH") & (z.date == a.date)].item()
        j = int(a.i % 1440)
        obs = [a.trades_o, a.trades_q / a.trades_v, a.trades_c, a.trades_v]
        if m[r, j, 3] > 0:
            assert np.allclose(m[r, j], obs, rtol=1e-8, atol=1e-10)
            continue
        m[r, j] = obs
        patch.append((a.date, r, j, *obs))
    return m, pd.DataFrame(
        patch, columns=["date", "row", "utc_min", "open", "vwap", "close", "volume"]
    )


def clock():
    z, r = bars.calendar()
    assert CAL.equals(bars.CAL)
    d = np.flatnonzero(CAL.weekday < 5)
    ny = (
        (TRADE_DAYS + pd.Timedelta(hours=10))
        .tz_localize("America/New_York")
        .tz_convert("UTC")
    )
    t = ny.hour.to_numpy() * 60
    assert (ny.minute == 0).all() and set(t) == {840, 900}
    q = r[d]
    s = z.symbol.to_numpy()[q]
    order = np.argsort(
        np.select([s == "BTC", s == "ETH"], [-2, -1], default=0), axis=1, kind="stable"
    )
    rows = np.take_along_axis(q, order, axis=1)
    assert (z.symbol.to_numpy()[rows[:, 0]] == "BTC").all() and (
        z.symbol.to_numpy()[rows[:, 1]] == "ETH"
    ).all()
    return z, rows.ravel(), np.repeat(d, N), np.repeat(t, N), order.ravel() + 1


def prior_funding(r, t):
    f = bars.panel("fund")
    hours = (t // 60)[:, None] - np.arange(24, 0, -1)
    hist = f[r[:, None] + hours // 24, hours % 24]
    when = (hours * 60 - t[:, None]) * 60000 + hist[:, :, 1]
    ok = np.isfinite(hist[:, :, 0]) & (when <= -15 * 60000) & (when >= -24 * 3600000)
    j = 23 - np.argmax(ok[:, ::-1], axis=1)
    return tuple(
        np.where(ok.any(1), y[np.arange(len(r)), j], np.nan)
        for y in (hist[:, :, 0], -when / 60000)
    )


def export_opens():
    z, r, d, t, rank = clock()
    oid = np.arange(len(d))
    symbols = z.symbol.to_numpy()[r]
    assert (z["rank"].to_numpy()[r] == rank).all()
    adm = universe(N)
    liq = adm.median30.to_numpy()[d * N + rank - 1]
    assert (symbols == adm.symbol.to_numpy()[d * N + rank - 1]).all()
    m, patch = tape()
    save(patch, OUT / "eth_patch.csv")
    minutes = t[:, None] - np.arange(35, 0, -1)
    a = m[r[:, None], minutes]
    n = ((a[:, :, 3] > 0) & (a[:, :, 2] > 0) & np.isfinite(a).all(2)).sum(1)
    p0 = a[:, 4, 2]
    px = a[:, -1, 2]
    ret = np.where(n == 35, px / p0 - 1, np.nan)
    fiv = t[:, None] // 5 - np.arange(7, 0, -1)
    q = bars.panel("flow")[r[:, None], fiv[:, 1:]]
    amount = q[:, :, bars.Q].sum(1)
    buy = q[:, :, bars.B].sum(1)
    assert all(
        not ((r == b.row) & (t - 30 <= b.utc_min) & (t > b.utc_min)).any()
        for b in patch.itertuples()
    )
    assert np.allclose(
        (a[:, 5:, bars.VWAP] * a[:, 5:, bars.VOLUME]).sum(1)[n == 35], amount[n == 35]
    )
    flow = (
        np.divide(
            2 * buy,
            amount,
            out=np.full_like(amount, np.nan),
            where=(n == 35) & (amount > 0),
        )
        - 1
    )
    chk = bars.panel("conflict")[r[:, None], fiv]
    old_fee, age = prior_funding(r, t)
    step = bars.panel("step")[r - 1, 0]
    assert (step[np.isin(symbols, ["BTC", "ETH"])] == 0.001).all()
    tradable = notices.eligible(np.ones((len(CAL) * 96, N), dtype="i1"), 480)[
        96 * d + t // 15, rank - 1
    ].astype(bool)
    cut, end = notices.exchange_times(z)[r].T.astype("int64") - d * 1440 - t
    macro = pd.read_csv(IR / "sources/macro.csv", parse_dates=["utc"])
    assert (macro.status == "confirmed").all()
    assert set(macro.kind) == {"EMPLOYMENT", "CPI"}
    day = (macro.utc.dt.normalize() - CAL[0]).dt.days
    event = np.full(len(CAL), "none", dtype="U14")
    assert not day.duplicated().any()
    assert (
        (macro.utc + pd.Timedelta(minutes=15))
        .dt.tz_localize("UTC")
        .dt.tz_convert("America/New_York")
        .dt.hour
        < 10
    ).all()
    event[day] = macro.kind
    # Prior calendar for the exchange-open status only. No account or returns series.
    ny = (
        pd.read_csv(
            DST / "calendar.csv.gz", usecols=["date", "xnys"], parse_dates=["date"]
        )
        .set_index("date")
        .loc[CAL, "xnys"]
    )
    df = pd.DataFrame(
        dict(
            oid=oid,
            date=CAL[d].strftime("%Y-%m-%d"),
            day=d,
            t=t,
            row=r,
            rank=rank,
            pool=oid % N + 1,
            symbol=symbols,
            median30=liq,
            step=step,
            allowed=tradable,
            cut_min=np.where(cut < 1440, cut, 9999),
            terminal=np.where(end < 1440, end, 9999),
            start=p0,
            close=px,
            bars=n,
            ret=ret,
            amount=amount,
            flow=flow,
            prev_rate=old_fee,
            age_min=age,
            bad5=(chk == 1).sum(1),
            absent5=(chk < 0).sum(1),
            event=event[d],
            xnys=ny.to_numpy()[d],
        )
    )
    save(df, SRC / "opens.csv.gz")
    full = (
        z[z["rank"] > 0]
        .groupby("symbol", as_index=False)
        .agg(first=("date", "min"), last=("date", "max"), days=("date", "size"))
    )
    full["final"] = full.symbol.isin(z.symbol[(z["rank"] > 0) & (z.date == CAL[-1])])
    full["old"] = full.symbol.str.endswith("@")
    save(full, SRC / "identities.csv")
    print(
        "weekdays/rows/ids/inc weekends/ETH fixes",
        len(TRADE_DAYS),
        len(df),
        df.symbol.nunique(),
        len(full),
        len(patch),
    )
    print(
        "bad windows/step NA/fee NA/cross-resolution flags/restrictions",
        sum(n < 35),
        sum(~np.isfinite(step)),
        sum(~np.isfinite(old_fee)),
        sum(df.bad5 > 0),
        sum(~tradable),
    )
    print(
        df.loc[
            (abs(ret) >= 0.006) & (df.terminal < 600),
            ["date", "symbol", "terminal", "ret", "allowed"],
        ]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip-hash", action="store_true")
    if not p.parse_args().skip_hash:
        verify()
    export_opens()
