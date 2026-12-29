"""Same-clock BTC/ETH market order costs across USDT, USDC and Bitfinex.

A snapshot is a displayed quote, never evidence of a particular fill.
Missing, stale, invalid, below-minimum and insufficient size stay in counts.
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import pandas as pd
import depth_history as history
from market import csv
from public_data import SRC, T
from quotes import CACHE, sha, epoch_ms
from pulse import COINS, END, FIELDS, HERE, START, SYMS, milliseconds

FEE = {"USDT": 5.0, "USDC": 4.0, "F0:USTF0": 0.0}
NOTIONALS = (150.0, 250.0)
STEP = 0.001
PRICES = FIELDS[5:]
CHANGE = milliseconds("2026-04-15T00:00:00+00:00")


def minimum(symbol, sample):
    if ":" in symbol:
        return np.zeros_like(sample)
    if symbol.startswith("BTC"):
        return np.where(sample < CHANGE, 100.0, 50.0)
    return np.full_like(sample, 20.0)


def live(stop):
    if not START < stop <= END or stop % 2000:
        raise ValueError("Check boundary")
    frames = []
    receipts = []
    health = []
    for folder in sorted(HERE.glob("[0-9]*")):
        for p in sorted(folder.glob("*.csv.gz")):
            slot = int(p.name.split(".")[0]) * 600000
            if slot >= stop or slot + 600000 <= START:
                continue
            df = pd.read_csv(p)
            assert df.columns.tolist() == FIELDS
            keep = df.loc[(df["sample"] >= START) & (df["sample"] < stop)]
            frames.append(keep)
            receipts.append(
                dict(
                    run=folder.name,
                    slot=slot,
                    rows=len(df),
                    used=len(keep),
                    sha256=sha(p),
                )
            )
        info = folder / "health.json"
        if info.exists():
            health.append(dict(run=folder.name, **json.loads(info.read_text())))
    y = pd.concat(frames, ignore_index=True)
    assert y.s.isin(SYMS).all() and (y["sample"] % 2000 == 0).all()
    assert (y.recv <= y["sample"]).all() and not y.duplicated(
        subset=["s", "sample"]
    ).any()
    if stop == END:
        assert len(health) > 0
        csv(pd.DataFrame(receipts), SRC / "pulse_capture.csv.gz")
        csv(pd.DataFrame(health), T / "pulse_health.csv")
    grid = np.arange(START, stop, 2000)
    return y, grid, (grid - START) // 3_600_000


def archived(clock, days):
    records = []
    frames = []
    cut = []
    for d in days:
        sample = epoch_ms(d) + np.arange(1440) * 60000 + 2000
        cut.append(sample)
        for sym in SYMS:
            path = history.path(sym, d)
            v = json.loads(path.with_suffix(".json").read_text())
            assert v["parsed"] == sha(path.with_suffix(".npz")) and v["parser"] == sha(
                history.Path(history.__file__)
            )
            assert sym == v["symbol"] and str(d) == v["day"]
            records.append(v)
            a = np.load(path.with_suffix(".npz"))["snap"][int(clock == "local")]
            frame = pd.DataFrame(a[:, 2:], columns=PRICES)
            frame["server"] = a[:, 0] * 0.001
            frame["recv"] = a[:, 1] * 0.001
            frame["lag"] = np.nan
            frame["sample"] = sample
            frame["s"] = sym
            frames.append(frame.loc[a[:, 0] > 0])
    x = pd.concat(frames, ignore_index=True)
    c = "recv" if clock == "local" else "server"
    assert (x[c] <= x["sample"] + 0.0001).all()
    if clock == "local" and len(days) == 11:
        csv(pd.DataFrame(records), SRC / "depth_history.csv")
    grid = np.concatenate(cut)
    return x, grid, grid // 86_400_000


def quantile(v, n):
    t = v[np.isfinite(v)]
    return float(np.quantile(t, n)) if len(t) else np.nan


def describe(v, name):
    return {
        f"{name}_{label}": quantile(v, n)
        for label, n in [("p50", 0.5), ("p95", 0.95), ("p99", 0.99)]
    }


def decode(frame, grid, sym, clock, budget):
    x = frame.loc[frame.s == sym].set_index("sample").reindex(grid)
    a = x[PRICES].to_numpy(dtype=float).reshape(len(x), 2, 5, 2)
    bid = a[:, 0, :, 0]
    ask = a[:, 1, :, 0]
    mid = (bid[:, 0] + ask[:, 0]) / 2
    valid = (
        np.isfinite(a).all(axis=(1, 2, 3))
        & (a > 0).all(axis=(1, 2, 3))
        & (bid[:, 0] < ask[:, 0])
        & (np.diff(bid, axis=1) < 0).all(1)
        & (np.diff(ask, axis=1) > 0).all(1)
    )
    seen = x.recv.to_numpy()
    ts = x.server.to_numpy()
    present = np.isfinite(seen) & np.isfinite(ts)
    age = grid - (ts if clock == "server" else seen)
    quantity = np.floor(budget / np.where(valid, mid, 1.0) / STEP + 1.0e-10) * STEP
    enough = (quantity > 0) & (quantity * mid >= minimum(sym, grid) - 1e-8)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = (ask[:, 0] - bid[:, 0]) / mid * 1e4
    info = dict(
        symbol=sym,
        requested=len(grid),
        observed=present.sum(),
        invalid=(present & ~valid).sum(),
        negative_delays=(seen < ts).sum(),
        raw_over5s=((grid - ts) > 5000).sum(),
        **describe(age, "age_ms"),
        **describe(seen - ts, "raw_rx_E_ms"),
        **describe(x.lag.to_numpy(), "sample_lag_ms"),
        **describe(spread[valid & (age <= 5000)], "spread_bp"),
    )
    assert not np.any(present & (age < -0.0001))
    return dict(
        present=present,
        valid=valid,
        age=age,
        mid=mid,
        a=a,
        quantity=quantity,
        enough=enough,
        spread=spread,
        info=info,
    )


def walk(book, side, depth, max_age):
    level = book["a"][:, int(side > 0)]
    px = level[:, :, 0]
    available = level[:, :, 1] * depth
    wanted = book["quantity"]
    use = np.minimum(
        available,
        np.maximum(0.0, wanted[:, None] - (np.cumsum(available, axis=1) - available)),
    )
    admitted = book["valid"] & (book["age"] <= max_age * 1e3) & book["enough"]
    match = admitted & (use.sum(1) >= wanted - 1.0e-12)
    full = np.where(match, (use * px).sum(1) / np.maximum(wanted, STEP), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = side * (full / book["mid"] - 1.0) * 10000
    assert (relative[match] >= -1.0e-8).all() and np.isfinite(relative[match]).all()
    fee = FEE[book["info"]["symbol"][3:]]
    return dict(
        match=match,
        admitted=admitted,
        touch=relative,
        price=full,
        fee=fee,
        cost=relative + fee * full / book["mid"],
        top=match & (available[:, 0] >= wanted - 1.0e-12),
    )


def distribution(x, key):
    v = x[np.isfinite(x)]
    return {key + "_mean": v.mean() if len(v) else np.nan, **describe(v, key)}


def blocks(diff, ids):
    # All observations within an hour (field) or one UTC date (history)
    # stay together. This describes sample stability, not long-run inference.
    n = np.bincount(ids, weights=np.isfinite(diff))
    s = np.bincount(ids, weights=np.nan_to_num(diff))
    chosen = np.random.default_rng(20261229).integers(0, len(n), (5000, len(n)))
    z = n[chosen].sum(1)
    estimates = s[chosen].sum(1) / np.where(z > 0, z, np.nan)
    return (
        dict(
            blocks=len(n),
            observed_blocks=(n > 0).sum(),
            cheaper_blocks=(s < 0).sum(),
            diff_low=quantile(estimates, 0.025),
            diff_high=quantile(estimates, 0.975),
        ),
        n,
        s,
    )


def measure_budget(frame, grid, unit, clock, budget):
    book = {sym: decode(frame, grid, sym, clock, budget) for sym in SYMS}
    health = [dict(clock=clock, amount=budget, **q["info"]) for q in book.values()]
    units, idx = np.unique(unit, return_inverse=True)
    records = []
    pairs = []
    for coin in COINS:
        sym = [s for s in SYMS if s.startswith(coin)]
        for side in (1, -1):
            for depth in (1.0, 0.5):
                for age in (5, 1):
                    tests = {s: walk(book[s], side, depth, age) for s in sym}
                    common = np.logical_and.reduce([k["match"] for k in tests.values()])
                    base = tests[coin + "USDT"]["cost"]
                    key = dict(
                        clock=clock,
                        asset=coin,
                        amount=budget,
                        side="buy" if side == 1 else "sell",
                        depth=depth,
                        max_age=age,
                    )
                    for s in sym:
                        ob = book[s]
                        test = tests[s]
                        d = np.where(common, test["cost"] - base, np.nan)
                        bo, n, delta = blocks(d, idx)
                        good = ob["valid"] & (ob["age"] <= age * 1e3)
                        p = test["cost"][common]
                        baseline = base[common]
                        records.append(
                            dict(
                                **key,
                                symbol=s,
                                fee=test["fee"],
                                requested=len(grid),
                                observed=int(ob["present"].sum()),
                                valid=int(ob["valid"].sum()),
                                fresh=int(good.sum()),
                                minimum=int((good & ~ob["enough"]).sum()),
                                admitted=int(test["admitted"].sum()),
                                top=int(test["top"].sum()),
                                short=int((test["admitted"] & ~test["match"]).sum()),
                                own=int(test["match"].sum()),
                                matched=int(common.sum()),
                                cheaper=int((p < baseline).sum()),
                                ties=int((p == baseline).sum()),
                                **distribution(test["touch"], "own_cross_bp"),
                                **distribution(test["cost"], "own_net_bp"),
                                **distribution(test["touch"][common], "cross_bp"),
                                **distribution(p, "net_bp"),
                                **distribution(d, "diff_bp"),
                                **bo,
                            )
                        )
                        if depth == 1 and age == 5:
                            total = np.bincount(
                                idx, weights=np.where(common, test["cost"], 0.0)
                            )
                            for k, u in enumerate(units):
                                pairs.append(
                                    dict(
                                        **key,
                                        symbol=s,
                                        unit=int(u),
                                        unit_start_ms=START + int(u) * 3600000
                                        if clock == "field"
                                        else int(u) * 86400000,
                                        matched=int(n[k]),
                                        net_sum=total[k],
                                        diff_sum=delta[k],
                                    )
                                )
    return [pd.DataFrame(x) for x in (records, health, pairs)]


def measure(frame, grid, unit, clock):
    groups = [measure_budget(frame, grid, unit, clock, budget) for budget in NOTIONALS]
    return [pd.concat(v, ignore_index=True) for v in zip(*groups, strict=True)]


def run(mode, until, months):
    if mode == "field":
        stop = milliseconds(until) if until else END
        results = [measure(*live(stop), "field")]
        output = "pulse"
        preview = stop < END
    else:
        results = [
            measure(*archived(clock, history.days()[:months]), clock)
            for clock in ("local", "server")
        ]
        output = "depth_history"
        preview = months < 11
    root = (CACHE / "preview") if preview else T
    root.mkdir(exist_ok=True, parents=True)
    for tables, suffix in zip(
        zip(*results, strict=True), ["", "_timestamps", "_blocks"], strict=True
    ):
        df = pd.concat(tables, ignore_index=True)
        csv(df, root / f"{output}{suffix}.csv")
        if suffix == "":
            assert (
                (df.requested >= df.observed).all()
                and (df.observed >= df.valid).all()
                and (df.valid >= df.fresh).all()
            )
            assert (df.fresh == df.admitted + df.minimum).all() and (
                df.admitted == df.own + df.short
            ).all()
            assert (df.matched <= df.own).all()
            print(
                df.loc[
                    (df.side == "buy")
                    & (df.depth == 1)
                    & (df.max_age == 5)
                    & (df.clock != "server"),
                    [
                        "symbol",
                        "amount",
                        "requested",
                        "observed",
                        "fresh",
                        "minimum",
                        "own",
                        "matched",
                        "net_bp_mean",
                        "net_bp_p95",
                        "diff_bp_mean",
                    ],
                ]
                .round(5)
                .to_string(index=False)
            )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("mode", choices=["field", "history"])
    arg.add_argument("--until", default="")
    arg.add_argument("--months", type=int, default=11, choices=range(1, 12))
    args = arg.parse_args()
    run(args.mode, args.until, args.months)
