"""Can the public trades feed replace a slow final one-minute kline?

Late exchange records are never carried into the early estimate. Do not
substitute a correct source after seeing which one agreed with the archive.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from market import csv
from forward import END, SYMS, milliseconds, now
from field import A, B, clock_fit, correction, read, rest
from quotes import CACHE
from public_data import T

WAIT = (100, 250, 500, 1000, 2000, 5000)
CLOCK = {"conservative": 1, "central": 0, "optimistic": -1}


def rebuild(x, n, include):
    # Input is sorted by exchange time then aggregate ID.
    m = x["minute"][include]
    p = x["p"][include]
    size = x["q"][include]
    buy = np.where(x["m"][include] == 0, size, 0.0)
    count = x["l"][include] - x["f"][include] + 1
    flat = {k: np.full(n, np.nan) for k in ("o", "h", "l", "c", "first", "last")}
    if len(m):
        idx, j = np.unique(m, return_index=True)
        end = np.r_[j[1:] - 1, len(m) - 1]
        flat["o"][idx] = p[j]
        flat["c"][idx] = p[end]
        flat["h"][idx] = np.maximum.reduceat(p, j)
        flat["l"][idx] = np.minimum.reduceat(p, j)
        flat["first"][idx] = x["f"][include][j]
        flat["last"][idx] = x["l"][include][end]
    for k, val in (
        ("v", size),
        ("q", p * size),
        ("V", buy),
        ("Q", p * buy),
        ("n", count),
    ):
        flat[k] = np.bincount(m, weights=val, minlength=n)
    return flat


def classify(ref, bar, x, received):
    official = ref["n"] > 0
    present = official & (x["n"] > 0)
    ok = {
        k: np.isclose(
            ref[k], x[k], rtol=0.0, atol=(1.0e-6 if k in ["q", "Q"] else 1.0e-8)
        )
        for k in ("o", "h", "l", "c", "v", "q", "V", "Q", "n")
    }
    first = x["first"] == bar["f"]
    last = x["last"] == bar["L"]
    ids = first & last & np.isfinite(bar["f"])
    move = np.sign(ref["c"] - ref["o"]) == np.sign(x["c"] - x["o"])
    imbalance = np.sign(2 * ref["Q"] - ref["q"]) == np.sign(2 * x["Q"] - x["q"])
    candle = np.logical_and.reduce([ok[k] for k in "ohlc"])
    same = np.logical_and.reduce(list(ok.values()))
    native = np.logical_and.reduce(
        [
            np.isclose(ref[k], bar[k], atol=1.0e-8, rtol=0.0)
            for k in ("o", "h", "l", "c", "v", "q", "V", "Q", "n")
        ]
    )
    native_c = np.isclose(ref["c"], bar["c"], rtol=0.0, atol=1.0e-8)
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.abs(x["c"] / ref["c"] - 1.0) * 1e4
        value_error = np.abs(x["q"] / ref["q"] - 1.0) * 1e4

    def count(k):
        return int(np.count_nonzero(k))

    def q(v, pct):
        return float(np.quantile(v[present], pct)) if present.any() else np.nan

    native_now = received & official
    fallback = present & ~received
    return dict(
        expected=len(official),
        rest=int(np.isfinite(ref["n"]).sum()),
        active=count(official),
        available=count(present),
        empty=count(official & ~present),
        **{f"diff_{k}": count(present & ~ok[k]) for k in ok},
        diff_first=count(present & ~first & np.isfinite(bar["f"])),
        diff_last=count(present & ~last & np.isfinite(bar["L"])),
        full_ids=count(present & ids),
        diff_sign=count(present & ~move),
        diff_imbalance=count(present & ~imbalance),
        close_exact=count(present & ok["c"]),
        ohlc_exact=count(present & candle),
        all_exact=count(present & same),
        close_over1=count(present & (error > 1.0)),
        quote_over1=count(present & (value_error > 1.0)),
        close_abs_p95=q(error, 0.95),
        close_abs_p99=q(error, 0.99),
        close_abs_max=q(error, 1.0),
        quote_abs_p95=q(value_error, 0.95),
        quote_abs_p99=q(value_error, 0.99),
        native=count(native_now),
        native_exact=count(native_now & native),
        added=count(fallback),
        added_close=count(fallback & ok["c"]),
        added_ohlc=count(fallback & candle),
        added_exact=count(fallback & same),
        added_wrong_sign=count(fallback & ~imbalance),
        mixed_close=count(native_now & native_c) + count(fallback & ok["c"]),
        mixed_exact=count(native_now & native) + count(fallback & same),
    )


def one(s, trades, bars, clock, stop):
    deadlines = np.arange(A, stop, 60000)
    shift, uncertainty = correction(clock, deadlines - 1000)
    # Choose the last finished probe before the deadline, not at a later point.
    open_clock = deadlines - 60000
    known = (trades["T"] >= open_clock[0]) & (trades["T"] < deadlines[-1])
    raw = trades.loc[known].sort_values("recv", kind="stable")
    unique = raw.drop_duplicates("a").sort_values(["T", "a"], kind="stable")
    i = (unique["T"].to_numpy("i8") - open_clock[0]) // 60000
    x = {k: unique[k].to_numpy() for k in ("p", "q", "m", "f", "l", "recv")}
    x["minute"] = i
    assert (x["l"] >= x["f"]).all()
    bar = (
        bars.sort_values("recv", kind="stable")
        .drop_duplicates("open_ms")
        .set_index("open_ms")
        .reindex(open_clock)
    )
    settled, _ = rest(s, stop)
    official = settled.set_index("open_ms").reindex(open_clock)
    b = {k: bar[k].to_numpy() for k in bar}
    r = {k: official[k].to_numpy() for k in official}

    def report(include, received, key, ms):
        a = rebuild(x, len(deadlines), include)
        row = classify(r, b, a, received)
        assert row["active"] == row["available"] + row["empty"]
        assert (
            row["added"] + row["native"] <= row["active"]
            and row["all_exact"] <= row["ohlc_exact"] <= row["close_exact"]
        )
        return dict(
            symbol=s,
            clock=key,
            wait_ms=ms,
            aggregates=len(i),
            duplicate_agg=len(raw) - len(unique),
            unclocked=int((~np.isfinite(shift)).sum()),
            **row,
        )

    for clock_name, sign in CLOCK.items():
        local = deadlines - shift - sign * uncertainty
        for ms in WAIT:
            gate = local + ms
            yield report(x["recv"] <= gate[i], b["recv"] <= gate, clock_name, ms)
    yield report(np.ones(len(i), bool), np.isfinite(b["recv"]), "eventual", -1)


def run(stop):
    if not A < stop <= B or now() < stop + 5000 or (stop - A) % 60000:
        raise ValueError("use a complete window")
    trades = read("trade", stop)
    bars = read("bar", stop)
    clock = clock_fit(read("sync", stop))
    out = []
    for s in SYMS:
        out.extend(
            one(s, trades.loc[trades.s == s], bars.loc[bars.s == s], clock, stop)
        )
    prefix = T if stop == B else CACHE / "preview"
    frame = pd.DataFrame(out)
    csv(frame, prefix / "early_bars.csv")
    print(
        frame.groupby(["clock", "wait_ms"])[
            [
                "expected",
                "active",
                "native",
                "available",
                "close_exact",
                "all_exact",
                "mixed_exact",
                "diff_imbalance",
            ]
        ]
        .sum()
        .loc["central"]
        .to_string()
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--until", default=END)
    run(milliseconds(arg.parse_args().until))
