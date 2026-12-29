"""First threshold crossing within each ongoing block stream.

No post-crossing amount or membership information enters a decision.
Directional aggregates only. Do not retain identifiable raw records.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cascade_data import START, END, MAJORS, FIELDS
from public_data import D0, epoch_ms, CACHE, SRC, T, ROOT, sha
from public_fills import retrieve
from market import csv
from legacy import Account, new_floors
from notices import terms, minutes_since_start

SUB = CACHE / "cascade_fast"
DAY = 86_400_000
ORIGIN = epoch_ms(D0)
DELAYS = (2, 10, 60, 120)
EXITS = (60, 240)
RETRY = 300


def first_cross(g, width, limit):
    times = g["t"].to_numpy(dtype=np.int64)
    assert (np.diff(times) > 0).all()
    size = width * 60_000
    blocks = times // size
    signed = g["signed"].to_numpy(dtype=float)
    sums = pd.Series(signed).groupby(blocks, sort=False).cumsum().to_numpy()
    idx = np.flatnonzero(np.abs(sums) >= limit)
    ix = idx[np.r_[True, np.diff(blocks[idx]) > 0]] if len(idx) else idx
    if not len(ix):
        return pd.DataFrame()
    close = np.searchsorted(blocks, blocks[ix], side="right") - 1
    tail = sums[close]
    return pd.DataFrame(
        dict(
            slot=blocks[ix],
            stamp=times[ix],
            width=width,
            at_cross=sums[ix],
            side=np.sign(sums[ix]).astype("i1"),
            block_px=(g.gross / g.volume).to_numpy()[ix],
            # These two columns are descriptive outcomes. Never filter on them.
            lost_by_close=np.abs(tail) < limit,
            opposite_by_close=(sums[ix] * tail < 0) & (np.abs(tail) >= limit),
        )
    )


def moments(df):
    f = df[df.dex.eq("hyperliquid") & df.liquidation_method.eq("market")].copy()
    f["t"] = (
        pd.to_datetime(f.timestamp, utc=True)
        .astype("datetime64[ms, UTC]")
        .astype("int64")
        - ORIGIN
    )
    f["volume"] = f["size"].astype("float64")
    f["gross"] = f.price.astype("float64") * f.volume
    f["signed"] = np.where(f.side.eq("sell"), f.gross, -f.gross)
    z = (
        f.groupby(["coin", "t"], sort=True)[["signed", "gross", "volume"]]
        .sum()
        .reset_index()
    )
    all_cross = []
    for coin, g in z.groupby("coin", sort=False, observed=True):
        w, limit = (1, 1e6) if coin in MAJORS else (15, 250000)
        hits = first_cross(g, w, limit)
        if len(hits):
            hits["symbol"] = coin
            all_cross.append(hits)
    return pd.concat(all_cross, ignore_index=True)


def collect():
    SUB.mkdir(parents=True, exist_ok=True)
    records = pd.read_csv(SRC / "cascade.csv")
    pieces = []
    code = sha(ROOT / "cascade_first.py")
    for item in records.itertuples():
        cache = SUB / (item.period + ".parquet")
        digest = SUB / (item.period + ".txt")
        if not (
            digest.exists()
            and cache.exists()
            and digest.read_text().split() == [item.sha256, code, sha(cache)]
        ):
            with tempfile.TemporaryDirectory(dir=SUB) as d:
                p = Path(d) / "public.parquet"
                retrieve(item, p)
                df = pq.read_table(p, columns=FIELDS, use_threads=False).to_pandas()
                assert len(df) == item.raw
                z = moments(df)
                del df
            z.to_parquet(cache, index=False)
            digest.write_text(f"{item.sha256} {code} {sha(cache)}\n")
        x = pd.read_parquet(cache)
        print(item.period, len(x), flush=True)
        pieces.append(x)
    return pd.concat(pieces, ignore_index=True)


def select(x):
    y = x.sort_values(["symbol", "stamp"]).copy()
    assert not y.duplicated(["symbol", "slot"]).any()
    assert y.stamp.between(START * DAY, END * DAY - 1).all()
    cool = 60 // y.width
    previous = y.groupby("symbol", sort=False).slot.diff()
    keep = (previous.isna() | (previous > cool)) & (
        y.slot * y.width >= START * 1440 + 60
    )
    y = y.loc[keep].copy()
    y["day"] = y.stamp // DAY
    y["asset"] = np.where(y.symbol.isin(MAJORS), y.symbol, "alts")
    y["unit_ok"] = y.symbol.str.fullmatch(
        r"[A-Z][A-Z0-9]{1,14}"
    ) & ~y.symbol.str.startswith(("KPEPE", "KBONK", "KSHIB", "KFLOKI"))
    y["close"] = (y.slot + 1) * y.width * 60
    return y


def orders(y, a):
    z = a.z
    floor = new_floors(z)
    ranked = z.loc[(z.day >= START) & (z["rank"] > 0), ["day", "symbol", "rank"]].copy()
    ranked = ranked.loc[~ranked.duplicated(["day", "symbol"], keep=False)]
    ranked["row"] = ranked.index
    x = y.merge(ranked, on=["symbol", "day"], how="left", validate="m:1")
    x["reason"] = np.select(
        [~x.unit_ok, x["rank"].isna(), x.stamp >= (END * DAY - 5 * 3600_000)],
        ["unit", "outside", "end"],
        default="candidate",
    )
    for r in terms().itertuples():
        known = x.stamp >= minutes_since_start(r.eligible_from) * 60_000
        cutoff = minutes_since_start(
            r.settlement if pd.isna(r.restrict_from) else r.restrict_from
        )
        affected = (
            x.symbol.eq(r.symbol)
            & known
            & (x.close + 60 + 240 * 60 + RETRY >= cutoff * 60)
        )
        x.loc[affected, "reason"] = "notice"
    x["step"] = np.nan
    x["lots"] = 0
    x["ref"] = np.nan
    x["notional"] = 0.0
    for r in x[x.reason == "candidate"].itertuples():
        i = int(r.row)
        # Last fully closed bar with at least two seconds for publication.
        t = (r.stamp - 2000) // 60_000 - 1
        j = i + t // 1440 - r.day
        assert z.id.iloc[j] == z.id.iloc[i] and z.day.iloc[j] == t // 1440
        assert a.ranks[r.day, int(r.rank) - 1] == i
        _, _, px, v = a.tape[j, t % 1440]
        step, _, cap = a.rules[i]
        x.at[r.Index, "step"] = step
        x.at[r.Index, "ref"] = px
        if not (px > 0 and v > 0 and step > 0):
            x.at[r.Index, "reason"] = "unpriced"
            continue
        amount = 250.0 if r.asset != "alts" else 50.0
        lots = int(np.floor(min(amount / px, 0.001 * v, cap) / step + 1e-10))
        if not lots or lots * step * px + 1e-9 < floor[i]:
            x.at[r.Index, "reason"] = "minimum"
            continue
        x.at[r.Index, "reason"] = "scheduled"
        x.at[r.Index, "lots"] = lots
        x.at[r.Index, "notional"] = lots * step * px
    x = x.sort_values(["stamp", "symbol"], kind="stable").reset_index(drop=True)
    x["event"] = np.arange(len(x))
    return x


def arrivals(x):
    # x.stamp is milliseconds since D0. Round UP, never to the closest tick.
    return {
        **{str(d): ((x.stamp + 999) // 1000 + d) for d in DELAYS},
        "bar": x.close + 60,
    }


def main():
    df = orders(select(collect()), Account())
    valid = df.ref.gt(0)
    df["suspicious"] = valid & ~(df.block_px / df.ref).between(0.5, 2.0)
    df.to_parquet(SUB / "events.parquet", index=False)
    summary = df.groupby(["asset", "symbol", "reason"], as_index=False).agg(
        events=("side", "size"),
        days=("day", "nunique"),
        late_drop=("lost_by_close", "sum"),
        changed=("opposite_by_close", "sum"),
        longs=("side", lambda x: (x == 1).sum()),
        suspicious=("suspicious", "sum"),
        notional=("notional", "sum"),
    )
    csv(summary, T / "first_schedule.csv")
    assert not df.loc[df.reason.eq("scheduled"), "suspicious"].any(), (
        "review unit identity"
    )
    print(df.groupby(["asset", "reason"]).size(), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
