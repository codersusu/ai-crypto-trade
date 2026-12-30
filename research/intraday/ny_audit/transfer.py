"""Known December sensitivity to clocks, volume, input gaps and venue flows.

Do not count outcomes across venues as independent observations. Use the same
entry list only to isolate execution, the real venue model remains separate.
"""

import argparse
import gc
import numpy as np
import pandas as pd
from common import SRC, T, csv
from opportunities import calendar
from features import Inputs, histories, F, M2
from pressure import shifted_plans, shift_features
from december import model, charges, KEY
from sim import run, stats, confirmation
from venue_market import Venue, read_bars
from dec_checks import OkxCheck


def table(venue, part):
    ext = ".csv.gz" if part == "features" else ".csv"
    return pd.read_csv(T / f"dec_{venue}_{part}{ext}", float_precision="round_trip")


def summarize(m, data, rule, selection, case="base", shift=0, note="untouched"):
    c = charges(m.mode, case)
    plans = shifted_plans(data, rule, shift)
    t, _ = run(m, plans, c, risk=True)
    v = stats(t, "dec")
    v.pop("cagr", None)
    return dict(
        venue=m.mode,
        rule=rule,
        selection=selection,
        case=case,
        shift=shift,
        lag=m.lag,
        method=note,
        dates="|".join(p.date for p in plans),
        extend_dates="|".join(p.date for p in plans if p.extend == 1),
        contribution=t.loc[t.date == KEY, "net"].sum() if len(t) else np.nan,
        **v,
    )


def gate_bound(m, inputs, d, x):
    fit = model()[0]
    old = {s: m.bars[s]["q"].copy() for s in m.bars}
    for path in ["l", "h"]:
        for s in m.bars:
            frame = read_bars("gate", s, "5m")
            k = frame[frame.estimate == 1]
            from venue_market import pos

            m.bars[s]["q"][pos(k.ms.to_numpy()) + 4] = (
                k.v.to_numpy() * k[path].to_numpy()
            )
        daily = histories(m, calendar(), inputs.cb)
        ref = d[["date", "asset"]].merge(
            daily, on=["date", "asset"], validate="one_to_one"
        )
        z = x.assign(turnover20=ref.turnover20)
        d["gate_" + path] = fit.predict(z[M2])
        for s in m.bars:
            m.bars[s]["q"][:] = old[s]


def per_market(venue):
    results = []
    m = OkxCheck(venue) if venue == "okx" else Venue(venue)
    a, b, *_ = model()
    z = table(venue, "features")
    d = table(venue, "scores")
    assert np.allclose(a.predict(z[M2]), d.M2_bp, atol=1e-8)
    assert np.allclose(b.predict(z[F]), d.F_bp, atol=1e-8)
    inputs = Inputs(m)
    inputs.oi = m.oi
    if venue == "gate":
        gate_bound(m, inputs, d, z)
    q = shift_features(m, inputs, z, 5)
    d["F_moving_bp"] = b.predict(q[F])
    delayed = [confirmation(m, r, 5) for r in d.itertuples()]
    d["perp_moving"], d["spot_moving"], d["dual_moving"] = zip(*delayed, strict=True)
    d["oi_missing"] = z.oi_change.isna()
    d["missing_cb"] = z.cb20.isna()
    d["all_inputs"] = z[M2].notna().all(axis=1)
    d["both_late"] = a.predict(z.assign(cb20=z.cb_mult_15, oi_change=z.at_oi_lag30)[M2])
    d["late_oi"] = a.predict(z.assign(oi_change=z.at_oi_lag30)[M2])
    for variant in [
        "M2_bp",
        "cb_lag",
        "ignoring_oi",
        "ignore_cb",
        "both_late",
        "late_oi",
        "static40",
        "substitute_1h",
        "gate_h",
        "gate_l",
    ]:
        if variant not in d:
            continue
        choice = d.assign(accept=d[variant] > 0)
        for rule in ["M2_8", "M2_dual", "M2_F"]:
            results.append(summarize(m, choice, rule, "own", note=variant))
    for label in ["listed", "own"]:
        w = d.assign(accept=d.given) if label == "listed" else d.copy()
        for rule in ["M2_8", "M2_dual", "M2_F"]:
            for lag in (0, 500, 2000):
                m.lag = lag
                results.append(summarize(m, w, rule, label, note="latency"))
            m.lag = 500
            adjusted = w.assign(dual=w.dual_moving.astype(int), F=w.F_moving_bp > 0)
            for case in ["wait6", "joint"]:
                results.append(
                    summarize(m, adjusted, rule, label, case, 5, note="moving")
                )
            if label == "listed" and rule == "M2_dual":
                for venue2 in ("okx", "bitget", "gate"):
                    if not (T / f"dec_{venue2}_scores.csv").exists():
                        continue
                    peer = table(venue2, "scores")
                    p = w.merge(
                        peer[["date", "asset", "side", "dual"]],
                        on=["date", "asset", "side"],
                        how="left",
                        suffixes=("", "_other"),
                    )
                    assert p.loc[p.accept, "dual_other"].notna().all()
                    results.append(
                        summarize(
                            m,
                            p.assign(dual=p.dual_other),
                            rule,
                            label,
                            note="flow_" + venue2,
                        )
                    )
    if m.retries:
        csv(
            pd.DataFrame(m.retries).drop_duplicates("url"),
            venue + "_sensitivity_retry.csv.gz",
            SRC,
        )
    if venue == "bitget":
        del m, inputs
        gc.collect()
        dump = Venue("bitget", bitget_dump=True)
        for rule in ["M2_8", "M2_dual", "M2_F"]:
            results.append(
                summarize(
                    dump, d.assign(accept=d.given), rule, "listed", note="seconds_dump"
                )
            )
        if dump.retries:
            csv(
                pd.DataFrame(dump.retries).drop_duplicates("url"),
                venue + "_dump_retry.csv.gz",
                SRC,
            )
    x = pd.DataFrame(results)
    print(
        venue,
        x[(x.rule == "M2_dual") & (x.lag == 500)][
            ["selection", "method", "case", "trades", "extensions", "net"]
        ]
        .round(3)
        .to_string(index=False),
        flush=True,
    )
    csv(x, "transfer_" + venue + ".csv")
    csv(d, "transfer_" + venue + "_scores.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("venues", nargs="*", default=["okx", "bitget", "gate"])
    for item in p.parse_args().venues:
        per_market(item)
        gc.collect()
