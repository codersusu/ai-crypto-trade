"""Replay all three disputed dates as complete print replacements.

A separate memory view is essential. Unobserved transactions are missing, never
filled from the better-looking archive. The historically lagged universe is fixed.
"""

import argparse
import numpy as np
import pandas as pd
from panel import CAL, panel
from notices import eligible
from archive import TABLE, CACHE
from repair import set_day
from disputes import DAYS
from replay import Account, signal, Scenario
from evaluate import periods, measure, OUT, write_csv
from accounting import reconstruct
from signals import features, model, classes, oi_classes, HORIZONS, ML_START


def alternative(expanded):
    a = Account()
    tape = panel("minute", "c")
    flow = panel("flow", "c")
    step = panel("step", "c")
    if expanded:
        cases = pd.read_csv(TABLE / "triangulation.csv")
        cases = cases[cases.status == "ok"]
        assert not cases.row.duplicated().any()
        folder = "corroborate"
    else:
        cases = pd.read_csv(TABLE / "disputes.csv")
        assert set(cases.day) == set(DAYS) and len(cases) == cases.row.nunique() == 108
        folder = "alt"
    a.replaced = set(cases.day)
    a.expanded = expanded
    for v in cases.itertuples():
        assert a.z.loc[v.row, "pair"] == v.pair
        assert a.z.loc[v.row, "date"] == pd.Timestamp(v.day)
        x = np.load(CACHE / folder / f"{v.pair}_{v.day}.npy")
        assert int(np.nansum(x[:, 6])) == v.tape
        set_day("m1", v.row, x, [tape, flow, step])
    a.tape = tape
    a.five = flow
    a.rules[:, 0] = np.roll(step[:, 0], 1)
    return a


def recompute(a, mode):
    x = features(mode, sources={"flow": a.five})
    if mode == "main":
        # Always keep the original training features and labels. The extended
        # print comparison also touches early dates, but cannot retrain a
        # different trading model. Compare forecasts on every unaffected date.
        score_inputs = x
        if a.expanded:
            score_inputs = {}
            for key, vals in x.items():
                tmp = np.load(CACHE / f"x_{key}.npy", mmap_mode="c")
                tmp[ML_START * 96 :] = vals[ML_START * 96 :]
                score_inputs[key] = tmp
        pred, _ = model(score_inputs)
        base = np.load(CACHE / "prediction.npy", mmap_mode="r")
        affected = np.repeat(CAL.isin(affected_dates(a)), 96)
        np.testing.assert_array_equal(pred[~affected], base[~affected])
        out = classes(x, np.load(CACHE / "binance_liq.npy"), pred)
    else:
        out = oi_classes(x)
    return out


def affected_dates(a):
    # The preceding 96 blocks plus the current one can reach just past
    # midnight of day 2. OI features have an extra ten-minute lag.
    return {
        pd.Timestamp(d) + pd.Timedelta(days=t) for d in a.replaced for t in (0, 1, 2)
    }


def evaluate(a, name, alt):
    base = signal(name)
    h = HORIZONS[name]
    alt = eligible(alt, h)
    cases = pd.read_parquet(OUT / f"scenarios_{name}.parquet").set_index(
        ["period", "scenario"]
    )
    changed = np.any(alt != base, axis=1)
    affected = set(CAL[np.flatnonzero(changed) // 96])
    allowed = affected_dates(a)
    assert affected <= allowed
    results = []
    for p, (start, stop) in periods(name).items():
        orig = cases.loc[p, "base"]
        daily, f = a.run(alt, h, start, stop, log=True)
        m = measure(daily)
        _, check = reconstruct(a, alt, h, start, stop, Scenario(), daily, f)
        window = slice(start * 96, stop * 96)
        old, new = base[window], alt[window]
        results.append(
            dict(
                rule=name,
                period=p,
                cells_changed=int((old != new).sum()),
                revived=int(((old == 0) & (new != 0)).sum()),
                removed=int(((old != 0) & (new == 0)).sum()),
                flipped=int(((old * new) == -1).sum()),
                old_entries=int(orig.entries),
                new_entries=m["entries"],
                old_final=orig.final,
                new_final=m["final"],
                delta_usdt=m["final"] - orig.final,
                old_cagr=orig.cagr,
                new_cagr=m["cagr"],
                delta_pp=100 * (m["cagr"] - orig.cagr),
                old_dd=orig.drawdown,
                new_dd=m["drawdown"],
                new_forced=m["forced"],
                new_worst_one=m["one_min"],
                **check,
            )
        )
    return results


def main(modes, expanded):
    a = alternative(expanded)
    tag = "expanded" if expanded else "substitution"
    for mode in modes:
        rows = []
        for n, m in recompute(a, mode).items():
            rows.extend(evaluate(a, n, np.ascontiguousarray(m)))
        df = pd.DataFrame(rows)
        print(
            df.query("period=='late'")[
                ["rule", "cells_changed", "delta_pp", "new_cagr"]
            ]
            .round(5)
            .to_string(index=False),
            flush=True,
        )
        df.to_parquet(CACHE / f"{tag}_{mode}.parquet", index=False)
    if "oi" in modes:
        df = pd.concat(
            [pd.read_parquet(CACHE / f"{tag}_{m}.parquet") for m in ("main", "oi")]
        )
        assert set(df.rule) == set(HORIZONS)
        write_csv(df, tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes", nargs="+", choices=["main", "oi"])
    p.add_argument("--expanded", action="store_true")
    args = p.parse_args()
    main(args.modes, args.expanded)
