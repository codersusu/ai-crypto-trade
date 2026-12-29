"""Audit every order opportunity on the day containing the two largest moves."""

import numpy as np
import pandas as pd
from cascade_first import SUB, ORIGIN, arrivals
from first_data import eligible
from first_raw import sample, evaluate_raw, Account, STRESS as DAY
from market import csv
from public_data import T


def admission(x):
    held = {}
    out = []
    for r in x.sort_values(["entry", "stamp", "symbol"]).itertuples():
        held = {s: t for s, t in held.items() if t >= r.entry}
        why = "busy" if r.symbol in held else ("full" if len(held) >= 8 else "placed")
        if r.day == DAY:
            out.append((r.event, r.lag, r.hold, len(held), why))
        if why == "placed":
            held[r.symbol] = r.done
    return out


def events(a):
    s = eligible(False)
    q = pd.concat(
        [
            s[["event", "stamp", "row", "ref", "block_px"]].assign(lag=k, entry=t)
            for k, t in arrivals(s).items()
        ],
        ignore_index=True,
    )
    stats = pd.read_parquet(SUB / "results_alt.parquet")
    cash = pd.read_csv(T / "first_cash_orders.csv.gz", dtype={"lag": str})
    K = ["event", "lag", "hold"]
    x = stats.merge(q, on=["event", "lag"], validate="m:1")
    assert len(x) == len(stats)
    x["done"] = x.entry + np.where(x.entered, 60 * x.hold + x.exit_wait, 0).astype("i8")
    slots = []
    for _, g in x.groupby(["lag", "hold"]):
        slots.extend(admission(g))
    frame = pd.DataFrame(slots, columns=K + ["occupied", "order"])
    placed = x[x.day == DAY].merge(frame, on=K, validate="1:1")
    assert len(placed) == 570
    ix = pd.MultiIndex.from_frame(placed[K])
    placed["in_cash"] = ix.isin(pd.MultiIndex.from_frame(cash[K]))
    assert (placed.in_cash == (placed.order.eq("placed") & placed.entered)).all()
    # The five-minute interval surrounding an order is post-trade diagnostics only.
    row = placed.row.to_numpy().astype(int) + placed.entry.to_numpy() // 86400 - DAY
    i = placed.entry.to_numpy() // 300 % 288
    m = a.mark[row, i]
    assert (m > 0).all()
    placed["mark_open"] = m[:, 0]
    placed["mark_high"] = m[:, 1]
    placed["mark_low"] = m[:, 2]
    placed["mark_close"] = m[:, 3]
    placed["cross_ms"] = ORIGIN + placed.stamp
    placed["submit_ms"] = ORIGIN + 1000 * placed.entry
    cols = (
        K
        + "symbol side cross_ms submit_ms occupied order in_cash ref block_px request filled px out net mark_open mark_high mark_low mark_close".split()
    )
    z = sample()
    raw = evaluate_raw(a, z)
    result = placed[cols].copy()
    for method in ("trades", "same_aggressor"):
        sel = raw[(raw.method == method) & (raw.day == DAY) & (raw.asset == "alts")]
        fields = ["filled", "px", "out", "net"]
        assert len(sel) == len(placed)
        result = result.merge(
            sel[K + fields].rename(columns={k: f"{method}_{k}" for k in fields}),
            on=K,
            how="left",
            validate="1:1",
        )
    return result.sort_values(["hold", "lag", "submit_ms", "cross_ms", "symbol"])


if __name__ == "__main__":
    csv(events(Account()), T / "first_crash.csv.gz")
