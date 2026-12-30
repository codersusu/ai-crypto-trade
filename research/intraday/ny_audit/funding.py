"""Reconcile Binance USD-M funding settlements with complete monthly archives."""

import io
import json
import numpy as np
import pandas as pd
from common import (
    START,
    END,
    DEC,
    MAJORS,
    CACHE,
    SRC,
    OLD,
    T,
    csv,
    get,
    cache_bytes,
    ms,
    digest,
)
from vision import package, AUX, API, minute_frame


def collect(asset):
    out = []
    audit = []
    pair = asset + "USDT"
    for a, b in [(START, END), (END, DEC)]:
        start, stop = ms(a), ms(b)
        while start < stop:
            url = f"{API}fundingRate?symbol={pair}&startTime={start}&endTime={stop - 1}&limit=1000"
            path = AUX / f"{pair}_history_rates_{start}.json"
            if a != START or not path.exists():
                path = CACHE / f"{pair}_fund_{start}.json"
            if not path.exists():
                content = get(url)
                assert isinstance(json.loads(content), list)
                cache_bytes(path, content)
            x = json.loads(path.read_bytes())
            assert all(
                t["symbol"] == pair and start <= t["fundingTime"] < stop for t in x
            )
            out += x
            audit.append(
                dict(
                    kind="api",
                    asset=asset,
                    period=str(start),
                    url=url,
                    sha256=digest(path),
                    bytes=path.stat().st_size,
                    rows=len(x),
                )
            )
            if len(x) < 1000:
                break
            start = x[-1]["fundingTime"] + 1
    api = pd.DataFrame(out)
    assert api.fundingTime.is_unique and api.fundingTime.is_monotonic_increasing
    api["rate"] = pd.to_numeric(api.fundingRate)
    all_months = []
    for tag in pd.date_range(START, END, freq="MS", inclusive="left").strftime("%Y-%m"):
        raw, rec = package("fund", asset, tag)
        rows = pd.read_csv(io.BytesIO(raw))
        all_months.append(rows)
        audit.append(dict(**rec, rows=len(rows)))
    a = pd.concat(all_months, ignore_index=True)
    assert a.calc_time.is_unique
    left = api.loc[api.fundingTime < ms(END)]
    np.testing.assert_array_equal(left.fundingTime, a.calc_time)
    np.testing.assert_allclose(left.rate, a.last_funding_rate, rtol=0, atol=1e-14)
    grid = api.fundingTime.to_numpy()
    np.testing.assert_array_equal(
        grid // 28800000, np.arange(ms(START), ms(DEC), 28800000) // 28800000
    )
    mark = minute_frame(asset, "mark1").iloc[(grid - ms(START)) // 60000]
    mp = pd.to_numeric(api.markPrice, errors="coerce")
    price = np.where(mp > 0, mp, mark.o)
    assert np.isfinite(price).all() and (price > 0).all()
    z = pd.DataFrame(
        dict(
            asset=asset,
            ms=grid,
            utc=pd.to_datetime(grid, unit="ms", utc=True),
            rate=api.rate,
            price=price,
            proxy=~(mp > 0),
            mark_open=mark.o.to_numpy(),
            mark_low=mark.l.to_numpy(),
            mark_high=mark.h.to_numpy(),
            late_ms=grid % 28800000,
            archive=(grid < ms(END)),
        )
    )
    old = pd.read_csv(OLD / "tables" / (asset.lower() + "_funding.csv.gz"))
    np.testing.assert_allclose(
        old[["fundingTime", "rate", "px"]],
        z.loc[z.archive, ["ms", "rate", "price"]],
        rtol=2e-10,
    )
    csv(z, f"fund_{asset}.csv.gz")
    csv(audit, f"fund_{asset}.csv.gz", SRC)
    print(asset, len(z), z.proxy.sum(), z.late_ms.max())


def settlements(asset):
    return pd.read_csv(T / f"fund_{asset}.csv.gz", float_precision="round_trip")


if __name__ == "__main__":
    for asset in MAJORS:
        collect(asset)
