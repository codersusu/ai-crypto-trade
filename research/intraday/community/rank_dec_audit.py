"""Check the December selection clocks against independently packaged inputs."""

from datetime import date
import io
import json
import numpy as np
import pandas as pd

from rank_decision import (
    T,
    SRC,
    EARLY,
    DIGITS,
    ORIGIN,
    STOP,
    DAY,
    DATES,
    days,
    universe,
    request,
    choose,
    settlements,
    screen,
)
from public_data import unpack, location
from quotes import V1, sha, epoch_ms
from market import csv

MONTH = "2026-11"
FROM = epoch_ms(date(2026, 11, 1))
NOVEMBER = DATES.get_loc(pd.Timestamp("2026-11-01"))


def november(s, meta, labels, inventory, api):
    sym = inventory.get(s)
    present = MONTH in labels[s]["months"]
    valid = api[NOVEMBER : NOVEMBER + 30, 1]
    result = dict(
        symbol=s,
        catalog=int(present),
        market=meta.get(s, {}).get("status", "archived"),
        official_last=labels[s]["months"][-7:],
        history=int(np.isfinite(api[:, 0]).sum()),
        observations=np.isfinite(valid).sum(),
        archive=0,
        overlap=0,
        days_diff=0,
        omission=0,
        extra=0,
        abs_error=0.0,
        max_ratio=0.0,
        sha256="",
    )
    if not sym or sym["status"] != "ok":
        assert not present
        return result
    f, _ = location("d1", MONTH, s)
    assert f.exists() and sha(f) == sym["sha256"]
    b = unpack(f)
    frame = pd.read_csv(
        io.BytesIO(b), header=None, skiprows=int(not b[:1].isdigit()), usecols=[0, 7]
    )
    t = frame[0].to_numpy(dtype=np.int64) - FROM
    assert (
        (t % DAY == 0).all()
        and (t >= 0).all()
        and (t < 30 * DAY).all()
        and len(set(t)) == len(t)
    )
    old = np.full(30, np.nan)
    old[t // DAY] = frame[7].to_numpy()
    common = np.isfinite(old) & np.isfinite(valid)
    diff = np.abs(old[common] - valid[common])
    result.update(
        archive=len(frame),
        overlap=int(common.sum()),
        omission=int((np.isfinite(old) & ~np.isfinite(valid)).sum()),
        extra=int((np.isfinite(valid) & ~np.isfinite(old)).sum()),
        days_diff=int((diff > 1e-5 + np.abs(old[common]) * 1e-8).sum()),
        abs_error=diff.sum(),
        max_ratio=(diff / np.maximum(np.abs(old[common]), 1.0)).max(initial=0.0),
        sha256=sym["sha256"],
    )
    return result


def four_hour(s):
    bars, rec = request(
        s,
        "klines",
        dict(
            interval="4h",
            startTime=epoch_ms(ORIGIN),
            endTime=epoch_ms(STOP) - 1,
            limit=750,
        ),
    )
    raw = np.full((len(DATES), 6, 3), np.nan)
    first = epoch_ms(ORIGIN)
    stride = DAY // 6
    last = -1
    for row in bars:
        t = int(row[0]) - first
        assert t % stride == 0 and 0 <= t < len(DATES) * DAY and t > last
        last = t
        h = t // stride
        o, high, low, c = map(float, row[1:5])
        q, n, b = float(row[7]), int(row[8]), float(row[10])
        if (
            int(row[6]) == t + first + stride - 1
            and 0 < low <= min(o, c) <= max(o, c) <= high
            and 0 <= b <= q
            and n >= 0
            and np.isfinite([o, high, low, c, q, b]).all()
        ):
            raw[h // 6, h % 6] = c, q, b
    z = np.column_stack(
        [raw[:, -1, 0], raw[:, :, 1].sum(axis=1), raw[:, :, 2].sum(axis=1)]
    )
    z[~np.isfinite(raw).all(axis=(1, 2))] = np.nan
    return z, rec


def main():
    provenance = pd.read_csv(SRC / "rank_dec_candidates.csv.gz", keep_default_na=False)
    members = universe()
    reports = provenance[provenance.kind == "klines"].set_index("symbol")
    assert set(members) == set(reports.index)
    labels = (
        pd.read_csv(V1 / "sources/catalog_pairs.csv", keep_default_na=False)
        .set_index("symbol")
        .to_dict("index")
    )
    frame = pd.read_csv(V1 / "sources/daily_membership.csv.gz", keep_default_na=False)
    inventory = (
        frame[(frame.period == MONTH) & (frame.kind == "d1")]
        .set_index("symbol")
        .to_dict("index")
    )
    meta = {
        r["symbol"]: r
        for r in json.loads((V1 / "cache/catalog/info.json").read_bytes())["symbols"]
    }
    readings = []
    daily = {}
    for s in members:
        x, rec = days(s)
        assert rec["sha256"] == reports.loc[s, "sha256"]
        daily[s] = x
        readings.append(november(s, meta, labels, inventory, x))
    a = pd.DataFrame(readings)
    csv(a, T / "rank_dec_november.csv.gz")
    print(
        "November",
        a[["catalog", "archive", "overlap", "omission", "extra", "days_diff"]]
        .sum()
        .to_dict(),
        flush=True,
    )
    print(
        "No history despite archive",
        a.loc[(a.omission > 0) & (a.history == 0), "symbol"].to_list(),
        flush=True,
    )
    funding = provenance[provenance.kind == "fundingRate"]
    records = []
    paid, book = {}, {}
    for i, r in enumerate(funding.itertuples(), 1):
        s = r.symbol
        paid[s], m = settlements(s)
        assert m["sha256"] == r.sha256
        z, source = four_hour(s)
        book[s] = z
        base = daily[s]
        complete = np.isfinite(base[:, 1]) & np.isfinite(z[:, 1])
        diff = np.abs(base[complete, 1] - z[complete, 1])
        records.append(
            source
            | dict(
                complete=complete.sum(),
                bar_days=np.isfinite(z[:, 0]).sum(),
                missing=(np.isfinite(base[:, 0]) & ~np.isfinite(z[:, 0])).sum(),
                mismatches=(diff > 1e-5 + np.abs(base[complete, 1]) * 1e-8).sum(),
                abs_error=diff.sum(),
                max_ratio=(diff / np.maximum(1.0, np.abs(base[complete, 1]))).max(
                    initial=0
                ),
            )
        )
        if i % 20 == 0 or i == len(funding):
            print("4h", i, len(funding), flush=True)
    csv(pd.DataFrame(records), SRC / "rank_dec_four_hour.csv.gz")
    replica, ok = choose(screen(book), paid)
    assert ok
    replica = replica[replica["rank"] > 0].copy()
    replica["execution"] = replica.execution.astype(str)
    original = pd.read_csv(T / "rank_dec_admit.csv.gz")
    merged = original[original["rank"] > 0].merge(
        replica,
        on=["execution", "rank"],
        how="outer",
        validate="1:1",
        suffixes=("", "_4h"),
    )
    assert len(merged) == 1008
    merged["same"] = merged.symbol.eq(merged.symbol_4h)
    merged["error_bp"] = (merged.median30_4h / merged.median30 - 1) * 10000
    final = merged[merged.execution != str(EARLY)]
    print(
        "Same slots",
        merged.same.sum(),
        "December",
        final.same.sum(),
        "target",
        final.loc[final["rank"].isin(DIGITS), "same"].sum(),
        flush=True,
    )
    csv(merged, T / "rank_dec_compare.csv.gz")


if __name__ == "__main__":
    main()
