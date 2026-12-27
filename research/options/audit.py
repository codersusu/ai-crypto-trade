"""Reconcile saved prints, capacity and settlement cash flows. Independent of pricing simulator."""

from pathlib import Path
import pandas as pd, numpy as np

P = Path(__file__).resolve().parent


def read(n):
    return pd.read_csv(
        P / (n + ".csv" + (".gz" if n in ["orders", "weeks"] else "")), dtype={"trade_id": str}
    )


a = read("indices")
s = read("sources").set_index("key")
h = read("hourly_check")
m = read("metadata").set_index("instrument_name")
t = read("trades")
q = read("orders")
v = read("weeks")
r = read("summary")
assert len(h) == 12 and (h.hour_close == h.day_close).all()
assert len(a) == 2 * 877 and not a.duplicated(["asset", "day"]).any()
assert len(r) == 2 * 7 * 3 * 7 and not r.duplicated(["coin", "rule", "capital", "case"]).any()
assert s.error.isna().all() and len(m) == 412 and len(t) == 5283
assert (pd.to_datetime(v.date) + pd.Timedelta("7d") == pd.to_datetime(v.expiry)).all()
assert (
    s.index.is_unique
    and s.index.str.endswith("_trades").sum() == 412
    and s.index.str.endswith("_meta").sum() == 412
)
assert s[s.index.str.endswith("_trades")].rows.sum() == len(t)
assert q["case"].eq("standard").all() and v["case"].eq("standard").all()
labels = ["coin", "rule", "capital", "date"]
joined = q.merge(
    t,
    left_on=["symbol", "trade_id"],
    right_on=["instrument_name", "trade_id"],
    suffixes=("_sim", "_print"),
    validate="many_to_one",
)
assert (
    len(joined) == len(q)
    and (joined.direction == "buy").all()
    and joined.block_trade_id.isna().all()
    and joined.combo_id.isna().all()
)
assert not joined.duplicated(labels + ["symbol", "trade_id"]).any()
assert (joined.price_sim > joined.price_print).all() and (
    joined.quantity <= 0.1 * joined.amount + 1e-8
).all()
assert (joined.ts == joined.timestamp).all()
assert (
    joined.ts
    >= (pd.to_datetime(joined.date).astype("datetime64[ns]").astype("int64") // 10**6 + 9 * 3600000)
).all()
assert (
    joined.ts
    < (pd.to_datetime(joined.date).astype("datetime64[ns]").astype("int64") // 10**6 + 12 * 3600000)
).all()
x = joined.quantity / joined.symbol.map(m.min_trade_amount)
np.testing.assert_allclose(x, np.round(x))
cost = (
    joined.index_price
    * joined.quantity
    * (joined.price_sim + np.minimum(0.0003, 0.125 * joined.price_sim))
    * 1.002
)
np.testing.assert_allclose(cost, joined.cost, rtol=0, atol=1.0e-7)
joined["call_q"] = joined.quantity * joined.symbol.str.endswith("-C")
joined["put_q"] = joined.quantity * joined.symbol.str.endswith("-P")
agg = joined.groupby(labels).agg(
    call_q=("call_q", "sum"), put_q=("put_q", "sum"), paid=("cost", "sum")
)
w = v.set_index(labels)
np.testing.assert_allclose(
    agg.reindex(w.index).fillna(0.0), w[["call_q", "put_q", "paid"]], atol=1e-7
)
assert (v.paid <= v.capital_before * 0.10 + 0.000001).all() and (v.paid[~v.signal] == 0).all()
cal = a.set_index(["asset", "day"])
settle = cal.delivery.reindex(pd.MultiIndex.from_frame(v[["coin", "expiry"]])).values
np.testing.assert_allclose(settle, v.settle)
diff = settle - v.strike
raw = np.where(diff > 0, v.call_q, v.put_q) * np.abs(diff)
delivery = np.where(diff > 0, v.call_q, v.put_q) * np.minimum(
    0.125 * np.abs(diff), 0.00015 * settle
)
credit = (raw - delivery) * 0.998
np.testing.assert_allclose(credit, v.credit, atol=1.0e-7)
nav = v.capital + (credit - v.paid).groupby([v.coin, v.rule, v.capital]).cumsum()
np.testing.assert_allclose(nav, v.nav, rtol=0, atol=1e-7)
sums = v.groupby(labels[:3]).nav.agg(["last", "size"])
assert (sums["size"] == 103).all()
np.testing.assert_allclose(
    sums["last"], r[r["case"] == "standard"].set_index(labels[:3]).loc[sums.index, "final"]
)
assert np.isclose(r.cagr, (r.final / r.capital) ** (365 / 721) - 1).all()
print(
    "checked",
    len(r),
    "summaries,",
    len(v),
    "weekly accounts,",
    len(q),
    "orders,",
    len(t),
    "trades,",
    len(m),
    "metadata, max NAV error",
    max(abs(nav - v.nav)),
)

# Post-hoc attribution. Never select only completed straddles for a replay.
combo = t[
    t.combo_id.str.contains("-STRD-", na=False) & t.block_trade_id.isna() & (t.direction == "buy")
]
g = combo.groupby(["combo_id", "timestamp"])
assert g.instrument_name.nunique().eq(2).all() and g.amount.nunique().eq(1).all()
assert (0.10 * combo.amount < combo.instrument_name.map(m.min_trade_amount)).all()
print("Matched non-block straddle buy prints:", len(g), "large enough for 10% participation: 0")
for coin in ["BTC", "ETH"]:
    for rule in ["straddle", "cheap", "put_down"]:
        rows = v[(v.coin == coin) & (v.capital == 10000) & (v.rule == rule)].copy()
        pnl = rows.credit - rows.paid
        print(
            coin,
            rule,
            "planned minimum median and min",
            round(rows.min_plan.median(), 2),
            round(rows.min_plan.min(), 2),
            "highest 3 weekly dollar gains",
            round(pnl.nlargest(3).sum(), 2),
            "all weeks",
            round(pnl.sum(), 2),
        )
        if rule == "put_down":
            continue
        leg = joined[
            (joined.coin == coin) & (joined.capital == 10000) & (joined.rule == rule)
        ].copy()
        leg["side"] = leg.symbol.str[-1]
        grouped = leg.groupby(["date", "side"]).agg(
            paid=("cost", "sum"), amount=("quantity", "sum"), first=("ts", "min")
        )
        avg = (grouped.paid / grouped.amount).unstack()
        first = grouped["first"].unstack()
        paired = pd.concat([rows.set_index("date"), avg], axis=1)
        qty = paired[["call_q", "put_q"]].min(axis=1)
        payoff = abs(paired.settle - paired.strike)
        settle = (payoff - np.minimum(0.125 * payoff, 0.00015 * paired.settle)) * 0.998
        matched = (qty * (settle - paired.C - paired.P)).fillna(0.0).sum()
        print(
            "  equal quantities of C/P vs excess leg PnL using average unit cost",
            round(matched, 2),
            round(pnl.sum() - matched, 2),
            "median minutes between first fills of both sides",
            round(abs(first.P - first.C).median() / 60000, 1),
        )
