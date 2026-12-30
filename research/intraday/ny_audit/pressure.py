"""Separate changes in the fill, the observation clock and the training labels."""

from dataclasses import replace
import numpy as np
import pandas as pd
from common import csv
from sim import BASE, CASES, Market, trade, schedule, confirmation, run, stats
from baselines import orders
from performance import CORE, RAW, decisions, mainperiod
from features import Inputs, recent, since_entry, F
from ridge import load, fit, bounds, walk
from opportunities import within


def shifted_plans(signals, rule, shift):
    actions = orders(signals, rule)
    if not shift:
        return actions
    return [
        replace(
            p, judgment=p.judgment + shift, duration=p.duration + shift * (1 - p.extend)
        )
        if p.judgment
        else p
        for p in actions
    ]


def labels(m, d, c, shift):
    rows = []
    for r in d.itertuples():
        perp, spot, ok = confirmation(m, r, shift)
        row = dict(
            date=r.date,
            t=r.t,
            asset=r.asset,
            side=r.side,
            flow_perp=perp,
            flow_spot=spot,
            dual=int(ok),
        )
        for key in ["4", "8", "early"]:
            p = schedule(r, key)
            if key == "early":
                p = replace(p, judgment=p.judgment + shift, duration=p.duration + shift)
            z = trade(m, p, c)
            assert z["status"] == "filled", (p, c, z["status"])
            for name in ("net_bp", "exit_ms", "gross", "notional", "entry_px", "lots"):
                row[name + "_" + key] = z[name]
        assert row["lots_4"] == row["lots_8"] == row["lots_early"]
        row["inc_bp"] = row["net_bp_8"] - row["net_bp_early"]
        rows.append(row)
    return pd.DataFrame(rows)


def shift_features(m, inputs, x, offset):
    out = x.copy()
    if not offset:
        return out
    vals = []
    for r in x.itertuples():
        t = r.t + offset
        vals.append(
            {
                **since_entry(m, r.asset, r.side, t),
                **inputs.snapshot(r.asset, r.side, t + 241, "four_"),
            }
        )
    update = pd.DataFrame(vals)
    for k in update:
        out[k] = update[k]
    out["judge_ms"] += offset * 60000
    return out


def locked_fit(orig, y, new, model):
    # Reuse the published normalization and coefficients for a moved query,
    # leaving past labels and not-yet-retrained models unchanged.
    estimates = np.full(len(orig), np.nan)
    key = "inc_bp" if model == "F" else "net_bp_4"
    assert model == "F"
    for m in pd.period_range("2023-01", "2026-12", freq="M"):
        month = str(m)
        start, asof = bounds(month)
        mask = (orig.date >= start) & (orig.date < month + "-01") & (y.exit_ms_8 < asof)
        test = orig.date.str.startswith(month)
        pred = fit(model, orig.loc[mask, F], y.loc[mask, key], names=F)
        estimates[test] = pred.predict(new.loc[test, F])
    return estimates


def alternatives(m, d, x, y, inputs):
    z = shift_features(m, inputs, x, 5)
    locked = locked_fit(x, y, z, "F")
    cases = {
        **CASES,
        "low": replace(BASE, friction=1),
        "fee_only": replace(BASE, friction=0),
    }
    for case, c in cases.items():
        for shift in [0, 5] if c.delay == 6 else [0]:
            train = labels(m, d, c, shift)
            state = recent(z if shift else x, train)
            a = walk(state, train, "M2")[0]
            b = walk(state, train, "F")[0]
            if case == "base":
                np.testing.assert_allclose(a, d.M2_bp, equal_nan=True, atol=1e-8)
                np.testing.assert_allclose(b, d.F_bp, equal_nan=True, atol=1e-8)
                np.testing.assert_allclose(train.inc_bp, y.inc_bp, atol=1e-8)
            table = d[["date", "asset", "side"]].copy()
            table["prev40"] = state.prev40
            table["target4"] = train.net_bp_4
            table["targetF"] = train.inc_bp
            table["perp"] = train.flow_perp
            table["spot"] = train.flow_spot
            table["dual"] = train.dual
            table["M2_new"] = a
            table["F_new"] = b
            table["F_locked"] = locked if shift else d.F_bp
            table["M2_locked"] = d.M2_bp
            for retrain in [False, True]:
                data = d.assign(
                    dual=train.dual,
                    accept=a > 0 if retrain else d.accept,
                    F=b > 0 if retrain else table.F_locked > 0,
                )
                tag = dict(case=case, shift=shift, retrain=retrain)
                yield tag, data, c, table.assign(case=case, shift=shift)


def main():
    m = Market("gaps")
    x, y = load()
    d = decisions()
    inputs = Inputs(m)
    outcomes = []
    model = []
    for tag, data, c, table in alternatives(m, d, x, y, inputs):
        print(tag, flush=True)
        if tag["retrain"]:
            model.append(table)
        for rule in CORE:
            if rule in RAW and tag["retrain"]:
                continue
            if tag["shift"] and not rule.endswith(("F", "dual")):
                continue
            periods = ["test", "test_early", "late"]
            if mainperiod(rule) == "all":
                periods.append("all")
            for span in periods:
                mask = within(data, span)
                subset = data[mask]
                early = shifted_plans(subset, rule, tag["shift"])
                t, _ = run(m, early, c, risk=True)
                info = stats(t, span)
                old = d[mask]
                both = old.accept & subset.accept
                outcomes.append(
                    dict(
                        **tag,
                        period=span,
                        rule=rule,
                        flips=(old.accept != subset.accept).sum(),
                        drop=(old.accept & ~subset.accept).sum(),
                        add=(~old.accept & subset.accept).sum(),
                        flip_F=((old.F != subset.F) & both).sum(),
                        flip_dual=((old.dual != subset.dual) & both).sum(),
                        **info,
                    )
                )
    csv(outcomes, "pressure.csv")
    csv(pd.concat(model, ignore_index=True), "pressure_scores.csv.gz")


if __name__ == "__main__":
    main()
