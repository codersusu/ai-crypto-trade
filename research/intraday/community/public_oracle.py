"""Independent index-price fallback used only in retrospective funding accounting."""

from __future__ import annotations

from pathlib import Path
import tempfile
import zipfile
import numpy as np
import pandas as pd

from quotes import CACHE, fetch, epoch_ms
from public_data import SRC, T
from market import csv


def prices(c, tag):
    symbol = c + "USDT"
    url = (
        "https://data.binance.vision/data/futures/um/monthly/indexPriceKlines/"
        + symbol
        + "/1m/"
        + symbol
        + "-1m-"
        + tag
        + ".zip"
    )
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        f, h, n = fetch(url, Path(tmp))
        with zipfile.ZipFile(f) as arc:
            (name,) = arc.namelist()
            with arc.open(name) as stream:
                a = pd.read_csv(
                    stream, usecols=["open_time", "high", "low", "close", "close_time"]
                )
    a = a.sort_values("open_time")
    assert a.open_time.is_unique and a.close_time.eq(a.open_time + 59999).all()
    assert a.close.between(a.low, a.high).all() and (a.low > 0).all()
    a["end"] = a.open_time + 60000
    return a.set_index("end"), dict(
        asset=c, tag=tag, url=url, sha256=h, bytes=n, rows=len(a)
    )


def patch(
    c, stamp, oracle, mark, fallback, choose, targets, age, start, stop, logs, summary
):
    # The anchor values are never replaced. Rates and their actual payment
    # timestamps come exclusively from the venue being studied.
    bad = abs(age) > 90000
    assert not bad[0] and not bad[-1]
    cash = oracle[choose].copy()
    marks = mark[choose].copy()
    lag = age.copy()
    delta = np.maximum(
        abs(cash - oracle[np.maximum(choose - 1, 0)]),
        abs(cash - oracle[np.minimum(choose + 1, len(oracle) - 1)]),
    )
    hours = targets // 3600000 * 3600000
    replaced = np.zeros_like(bad)
    for tag in ("2026-05", "2026-07"):
        t = pd.Timestamp(tag + "-01")
        next_t = t + pd.DateOffset(months=1)
        if t.date() < start or next_t.date() > stop:
            continue
        prev, log = prices(c, tag)
        pos = np.flatnonzero(
            (hours >= epoch_ms(t.date())) & (hours < epoch_ms(next_t.date()))
        )
        # First record of the month lacks the prior month's minute here.
        seen = pos[1:]
        ind = prev.loc[hours[seen]]
        observed = ~bad[seen]
        index = ind.close.to_numpy()
        diff = 1e4 * (index[observed] / cash[seen[observed]] - 1)
        need = seen[~observed]
        assert np.isfinite(diff).all() and not np.isin(need, [0, len(choose) - 1]).any()
        assert (
            targets[need] - prev.loc[hours[need], "close_time"].to_numpy() > 0
        ).all()
        cash[need] = index[~observed]
        marks[need] = np.nan
        lag[need] = targets[need] - prev.loc[hours[need], "close_time"].to_numpy()
        delta[need] = np.maximum(
            prev.loc[hours[need], "high"].to_numpy() - cash[need],
            cash[need] - prev.loc[hours[need], "low"].to_numpy(),
        )
        replaced[need] = True
        logs.append(log)
        summary.append(
            dict(
                asset=c,
                tag=tag,
                replaced=len(need),
                matched=len(diff),
                mean_bp=diff.mean(),
                mean_abs_bp=np.abs(diff).mean(),
                p99_abs_bp=np.quantile(abs(diff), 0.99),
                max_abs_bp=abs(diff).max(),
            )
        )
    np.testing.assert_array_equal(bad, replaced)
    hourly = fallback[choose] & ~replaced
    assert (cash > 0).all() and (abs(lag) <= 90000).all()
    assert (stamp[choose[~bad]] == targets[~bad] - age[~bad]).all()
    return dict(
        oracle=cash,
        mark=marks,
        age_ms=lag,
        hourly=hourly,
        oracle_delta=delta,
        indexed=replaced,
        venue_offset_ms=age,
    )


def publish(logs, summary):
    csv(pd.DataFrame(logs), SRC / "public_index.csv")
    csv(pd.DataFrame(summary), T / "public_index.csv")
