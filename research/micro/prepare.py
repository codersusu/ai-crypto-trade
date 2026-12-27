"""Re-extract the original 100 USDT account exposures from the fourth-round research archive."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np

DEST = Path(__file__).resolve().parent
r = (Path(sys.argv[1]) if len(sys.argv) > 1 else DEST.parent / "crypto4").resolve()
soup = ["data", "extra", "third", "fourth", "fresh"]


def read(name, cols=None):
    rows = []
    for src in soup:
        df = pd.read_csv(r / "inputs" / src / (name + ".csv.gz"), usecols=cols, na_filter=False)
        if src != "data":
            df = df[~df.symbol.isin(["BTC", "ETH"])]
        rows.append(df)
    u = pd.concat(rows)
    assert not u.duplicated(["time", "symbol"]).any()
    u["date"] = pd.to_datetime(u.time, unit="ms").dt.strftime("%Y-%m-%d")
    return u


spec = pd.read_csv(r / "inputs/data/contracts.csv", na_filter=False).set_index("symbol")
px = read("klines").query("o>0 and l>0 and quote>0")
mk = read("markPriceKlines")
df = px[["date", "symbol", "o", "quote", "c", "l", "h"]].merge(
    mk[["date", "symbol", "l", "h", "c"]], on=["symbol", "date"], suffixes=("_t", ""), how="left"
)
for k in "lhc":
    df[k] = df[k].fillna(df[k + "_t"])
df = df.set_index(["date", "symbol"])
selected = []
for src in ["union", "base", "third", "fourth", "fresh"]:
    d = r / "results" / src / "ledger"
    x = pd.read_csv(d / "pure_whole_0_orders.csv.gz", float_precision="round_trip")
    x.symbol = x.symbol.str[2:]
    y = pd.read_csv(d / "pure_whole_0_nav.csv.gz", index_col="date", float_precision="round_trip")
    t = (
        x.drop_duplicates(["time", "symbol"], keep="last")
        .pivot(index="time", columns="symbol", values="position")
        .reindex(y.index)
        .ffill()
        .fillna(0.0)
    )
    t.index.name = "date"
    z = t.stack().rename("qty")
    z = z[z.abs() > 1.0e-10].to_frame().join(df, how="left").reset_index()
    assert z.o.notna().all()
    for col, q in [("perp_long", z.qty.clip(lower=0)), ("perp_short", -z.qty.clip(upper=0))]:
        np.testing.assert_allclose(
            (q * z.c).groupby(z.date).sum().reindex(y.index, fill_value=0.0), y[col], atol=1.0e-8
        )
    z["previous"] = z.date.map(y.nav.shift().fillna(100))
    z["adverse_equity"] = z.date.map(y.adverse)
    z["close_equity"] = z.date.map(y.nav)
    z["pool"] = src
    z["score"] = -z.qty * (z.h - z.o) / z.previous
    rank = (
        z.query("qty<0")
        .sort_values(["score", "date", "symbol"], ascending=[False, True, True])
        .drop_duplicates("symbol")
        .head(3)
    )
    print(
        src, rank[["date", "symbol", "qty", "score", "o", "h"]].to_string(index=False), flush=True
    )
    for line in rank.itertuples():
        a = z[z.date == line.date].copy()
        a["focus"] = line.symbol
        selected.append(a)
sq = pd.read_csv(r / "results/squeeze.csv", float_precision="round_trip")
for name, v in sq.groupby("plan"):
    a = v[["date", "asset", "qty", "previous", "extreme_equity", "nav"]].rename(
        columns={"asset": "symbol", "extreme_equity": "adverse_equity", "nav": "close_equity"}
    )
    a["symbol"] = a.symbol.str[2:]
    a = a.join(df, on=["date", "symbol"])
    a["pool"] = "UNFI_" + name
    a["focus"] = "UNFI"
    selected.append(a)
x = pd.concat(selected)
x["step"] = x.symbol.map(spec.step)
x["max_market_qty"] = x.symbol.map(spec.max_market_qty)
assert x.step.notna().all()
x["extreme"] = np.where(x.qty > 0, x.l, x.h)
x["cash"] = x.adverse_equity - (x.qty * x.extreme).groupby([x["pool"], x.date, x.focus]).transform(
    "sum"
)
equity = x.cash + (x.qty * x.c).groupby([x["pool"], x.date, x.focus]).transform("sum")
np.testing.assert_allclose(
    equity[x.close_equity > 0], x.loc[x.close_equity > 0, "close_equity"], atol=1.0e-7
)
out = x[
    [
        "pool",
        "date",
        "focus",
        "symbol",
        "qty",
        "step",
        "max_market_qty",
        "o",
        "quote",
        "h",
        "l",
        "c",
        "previous",
        "adverse_equity",
        "close_equity",
        "cash",
    ]
].sort_values(["pool", "date", "focus", "symbol"])
print(
    "Total unique days and marks",
    x.date.nunique(),
    len(out[["date", "symbol"]].drop_duplicates()),
    flush=True,
)
out.to_csv(DEST / "exposure.csv", index=False)
q = read("fundingRate").merge(out[["date", "symbol", "o"]].drop_duplicates(), on=["date", "symbol"])
q["ms"] = q.time % 86400000
q = q[q.ms >= 3600000].copy()
q["mark"] = pd.to_numeric(q.mark, errors="coerce")
q["fallback"] = q.mark.isna() | (q.mark <= 0)
q.loc[q.fallback, "mark"] = q.loc[q.fallback, "o"]
q[["symbol", "date", "ms", "rate", "mark", "fallback"]].sort_values(
    ["date", "symbol", "ms"]
).to_csv(DEST / "funding.csv", index=False)
