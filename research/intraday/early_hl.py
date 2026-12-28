"""Earlier independent Hyperliquid archive, descriptive attribution only.

Credit metpie (CC BY 4.0) and Ironflow (ironflow.sh, CC BY-NC 4.0).
No record-level labels are released or used for trading or model training.
"""

import argparse
from hashlib import sha256
import numpy as np
import pandas as pd

from archive import CACHE, SOURCE
from external import raw, manifest
from panel import CAL, D, N, EPOCH, calendar
from liquidations import aggregate
from evaluate import write_csv
from eventstudy import legs, summarize
from inference import BLOCKS, block_sums, bounds

REV = "284a684f298fc7a55a01c5861cde010b9bc49e26"
FILE = "early_hl/liquidation_events.parquet"
URL = f"https://raw.githubusercontent.com/metpie/hyperliquid-liquidation-events/{REV}/liquidation_events.parquet"


def early_matrix(f):
    time = f.time.to_numpy(dtype="i8") * 1000
    s = (f.coin + "USDT").values
    value = f.notional_usd.values * np.where(f.side.eq("A"), -1, 1)
    g = aggregate(time, s, value, 300_000_000)
    z, r = calendar()
    eligible = z.iloc[r.ravel()][["day", "pair", "rank"]]
    g["day"] = g.slot // 96
    mapped = g.merge(eligible, on=["day", "pair"], how="inner", validate="many_to_one")
    a = np.zeros((D * 96, N))
    a[mapped.slot, mapped["rank"] - 1] = mapped.value
    # A full 15-minute window must lie within the observed time envelope.
    close = EPOCH * 1000 + np.arange(D * 96) * 900_000_000 - 300_000_000
    full = (close - 900_000_000 >= time.min()) & (close <= time.max())
    a[~full] = 0.0
    return a


def details():
    log = pd.read_csv(SOURCE / "early_hl.csv").iloc[0]
    assert (
        log.url == URL and sha256((CACHE / FILE).read_bytes()).hexdigest() == log.sha256
    )
    f = pd.read_parquet(CACHE / FILE)
    assert f.time.is_monotonic_increasing and f.side.isin(["A", "B"]).all()
    assert ((f.side == "A") == (f.liquidated_start_pos > 0)).all()
    assert ((f.side == "B") == (f.liquidated_start_pos < 0)).all()
    assert np.abs(f.px * f.sz - f.notional_usd).max() < 0.005001
    later = []
    items = pd.read_csv(SOURCE / "events.csv")
    for item in items[items.file.str.startswith("iron/")].itertuples():
        p = CACHE / item.file
        assert sha256(p.read_bytes()).hexdigest() == item.sha256
        data = pd.read_parquet(p, columns=["timestamp", "market", "issuer", "side"])
        y = data[data.issuer.fillna("").eq("") & data.market.str.endswith("-PERP")]
        later.append(y[["timestamp", "market", "side"]])
    iron = pd.concat(later, ignore_index=True)
    records = []
    for label, time, s, side in [
        ("metpie", f.time.values, f.coin, f.side.eq("A")),
        (
            "ironflow",
            iron.timestamp.to_numpy(dtype="datetime64[ms]").astype("i8"),
            iron.market,
            iron.side.eq("sell"),
        ),
    ]:
        times = pd.to_datetime(time, unit="ms")
        gap = np.diff(np.sort(time)) / 60000
        records.append(
            dict(
                source=label,
                first=times.min(),
                last=times.max(),
                fills=len(time),
                markets=s.nunique(),
                selling=side.sum(),
                buying=(~side).sum(),
                days=times.normalize().nunique(),
                max_gap_minutes=gap.max(),
                gaps_over_hour=(gap > 60).sum(),
                identical_rows=f.duplicated().sum() if label == "metpie" else np.nan,
            )
        )
    assert records[0]["last"] < records[1]["first"]
    write_csv(pd.DataFrame(records), "hl_inputs")
    print(pd.DataFrame(records).to_string(index=False), flush=True)
    return f


def stats(sig, label):
    # Pre-registered source window ends at t-5m, observed price starts at t.
    h = [15, 60, 240]
    rows = []
    series = []
    for holding in h:
        liq = legs(sig, holding, offset=0)
        valid = liq[liq.valid]
        daily = valid.groupby("day").net_bp.mean()
        series.append(daily)
        rows.append(
            dict(
                source=label,
                holding=holding,
                first_event=CAL[liq.day.min()],
                last_event=CAL[liq.day.max()],
                **summarize(liq),
            )
        )
    x = (
        pd.concat(series, axis=1)
        .reindex(
            range(
                min(s.index.min() for s in series),
                max(s.index.max() for s in series) + 1,
            )
        )
        .values
    )
    w = np.isfinite(x).astype(float)
    for length in BLOCKS:
        if length > len(x):
            continue
        b = block_sums(np.nan_to_num(x), length)
        count = block_sums(w, length)
        draws = np.divide(b, count, out=np.full_like(b, np.nan), where=count > 0)
        ci = bounds(np.nanmean(x, axis=0), draws)
        for i, row in enumerate(rows):
            row[f"lower{length}"] = ci["simultaneous_low"][i]
            row[f"upper{length}"] = ci["simultaneous_high"][i]
    return rows


def check():
    f = details()
    r = np.load(CACHE / "x_iron_ret.npy", mmap_mode="r")
    original = np.load(CACHE / "signal_IRON.npy", mmap_mode="r")
    rows = stats(original, "ironflow")
    keep = None
    for label, filled in [("metpie", f), ("metpie_dedup", f.drop_duplicates())]:
        value = early_matrix(filled)
        on = (np.abs(r) >= 0.01) & (np.sign(r) * value >= 100000)
        sig = np.where(on, -np.sign(r), 0).astype("i1")
        assert not np.any((sig != 0) & (original != 0))
        if keep is None:
            keep = sig
        rows += stats(sig, label)
        print(label, "changes", np.sum(keep != sig))
    out = pd.DataFrame(rows)
    write_csv(out, "hl_comparison")
    print(
        out[
            [
                "source",
                "holding",
                "n",
                "valid",
                "days",
                "first_bp",
                "net_bp",
                "day_bp",
                "ex_top_day_bp",
                "lower30",
                "upper30",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    if args.collect:
        manifest("early_hl", [raw((FILE, URL))])
    else:
        check()
