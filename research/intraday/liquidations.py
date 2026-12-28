"""Separate archived public liquidation messages from retrospective on-chain attribution."""

import numpy as np
import pandas as pd
from archive import CACHE, TABLE
from panel import D, N, EPOCH, calendar
from hashlib import sha256
from archive import SOURCE


def aggregate(ts_us, symbols, value, lag_us, date_check=None):
    # Right-open 15m windows. At an exact boundary the new message is for the next window.
    end = ((ts_us + lag_us - EPOCH * 1000) // 900_000_000) + 1
    ok = (end >= 0) & (end < D * 96)
    if date_check is not None:
        # Only the free first UTC day, indexed by receipt, including the final complete interval.
        ok &= (ts_us >= date_check) & (ts_us < date_check + 86_400_000_000)
    assert np.isfinite(value).all()
    return (
        pd.DataFrame(dict(slot=end[ok], pair=symbols[ok], value=value[ok]))
        .groupby(["slot", "pair"], as_index=False)
        .value.sum()
    )


def build():
    z, r = calendar()
    elig = z.iloc[r.ravel()][["day", "pair", "rank"]]
    records = []
    details = []
    files = pd.read_csv(SOURCE / "events.csv")
    for row in files.itertuples():
        path = CACHE / row.file
        assert sha256(path.read_bytes()).hexdigest() == row.sha256
        month = path.name[:7]
        if row.file.startswith("bnliq/"):
            venue = "binance"
            x = pd.read_csv(path)
            n = len(x)
            dup = int(x.duplicated().sum())
            x = x.drop_duplicates()
            assert x.side.isin(["buy", "sell"]).all()
            ts = np.maximum(x.timestamp.values, x.local_timestamp.values)
            qty = x.amount.values * x.price.values
            val = np.where(x.side == "buy", qty, -qty)
            lags = (x.local_timestamp - x.timestamp) / 1e6
            f = aggregate(
                ts, x.symbol.values, val, 0, pd.Timestamp(month).value // 1000
            )
            details.append(
                dict(
                    month=month,
                    venue=venue,
                    rows=n,
                    duplicates=dup,
                    med_delay_s=lags.median(),
                    p99_delay_s=lags.quantile(0.99),
                    over60s=(lags > 60).sum(),
                    gross_notional=qty.sum(),
                    included_rows=len(x),
                )
            )
        else:
            venue = "iron"
            y = pd.read_parquet(path)
            # Do not deduplicate anonymous identical fills: trade IDs were removed.
            x = y[y.issuer.fillna("").eq("") & y.market.str.endswith("-PERP")].copy()
            assert x.side.isin(["buy", "sell"]).all()
            ts = x.timestamp.to_numpy(dtype="datetime64[us]").astype("i8")
            val = np.where(x.side.eq("buy"), 1, -1) * x.notional_usd.values
            names = x.market.str.removesuffix("-PERP") + "USDT"
            f = aggregate(ts, names.values, val, 300_000_000)
            details.append(
                dict(
                    month=month,
                    venue=venue,
                    rows=len(y),
                    gross_notional=x.notional_usd.sum(),
                    included_rows=len(x),
                )
            )
        f["day"] = f.slot // 96
        g = f.merge(elig, on=["day", "pair"], how="inner", validate="many_to_one")
        details[-1].update(all_buckets=len(f), matched_buckets=len(g))
        records.append(g.assign(venue=venue))
    a = pd.concat(records, ignore_index=True)
    for venue, g in a.groupby("venue"):
        m = np.zeros((D * 96, N), dtype=np.float64)
        np.add.at(m, (g.slot.to_numpy(), g["rank"].values - 1), g.value.to_numpy())
        np.save(CACHE / (venue + "_liq.npy"), m)
    d = pd.DataFrame(details)
    d.to_csv(TABLE / "liquidation_coverage.csv", index=False, float_format="%.8g")
    print(
        d.groupby("venue")[
            [
                "rows",
                "included_rows",
                "duplicates",
                "over60s",
                "all_buckets",
                "matched_buckets",
            ]
        ].sum()
    )
    print(d[d.venue == "binance"][["med_delay_s", "p99_delay_s"]].describe())


if __name__ == "__main__":
    build()
