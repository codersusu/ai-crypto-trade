"""Conditional randomization and out-of-time calibration. No fitted cutpoints."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import T, csv
from opportunities import within
from ridge import load
from performance import decisions, MODELS
from sim import run, stats, Market, BASE, trade, schedule

SAMPLES = 20000
SEED = 37591
SPANS = ("test", "test_early", "late")


def simulate_mask(m, rows, points, prices, minimum, entry, capacities, limits, plans):
    # Vectorized portfolio bookkeeping. No resizing from after the trade.
    balance = np.full((rows.shape[1], points.shape[1]), 1000.0)
    for j in range(len(rows)):
        flag = rows[j]
        wanted = np.floor(0.60 * balance / (0.001 * prices[j]) + 1e-10)
        available = np.minimum(wanted, capacities[j])
        yes = (
            flag[:, None]
            & (wanted * 0.001 * prices[j] >= minimum[j])
            & (available * 0.001 * entry[j] >= minimum[j])
        )
        pnl = np.where(yes, available * points[j], 0)
        # Re-enter the full event engine whenever the minute would be too small.
        too_big = yes & (available > limits[j])
        for k in np.flatnonzero(too_big.any(0)):
            for amount in np.unique(wanted[too_big[:, k], k]):
                chosen = too_big[:, k] & (wanted[:, k] == amount)
                record = trade(m, plans[j][k], BASE, balance=balance[chosen, k][0])
                assert record["want"] == amount
                pnl[chosen, k] = record["net"]
        balance += pnl
    return balance - 1000


def random_masks(sample, grouping, rng):
    mask = sample.accept.to_numpy(bool)
    result = np.zeros((len(mask), SAMPLES + 1), dtype=bool)
    result[:, 0] = mask
    blocks = 0
    exposed = 0
    for _, g in sample.groupby(grouping):
        index = g.index.to_numpy()
        count = mask[index].sum()
        if count == len(index):
            result[index, 1:] = True
        elif count > 0:
            exposed += len(index)
            blocks += 1
            q = rng.random((len(index), SAMPLES))
            subset = np.argpartition(q, count - 1, axis=0)[:count]
            result[index[subset], np.arange(SAMPLES) + 1] = True
    assert (result.sum(0) == mask.sum()).all()
    return result, blocks, exposed


def randomize(m, d):
    output = []
    checked = pd.read_csv(T / "performance.csv")
    checked = checked[(checked.data == "gaps") & (checked["case"] == "base")]
    rng = np.random.default_rng(SEED)
    for span in SPANS:
        u = d[within(d, span)].copy().reset_index(drop=True)
        u["month"] = u.date.str[:7]
        u["year"] = u.date.str[:4]
        u["unit"] = 1
        u["quarter"] = pd.to_datetime(u.date).dt.to_period("Q")
        points = []
        entries = []
        minsize = []
        caps = []
        plans = []
        limits = []
        for r in u.itertuples():
            plan = schedule(r, "4")
            raw = []
            exits = []
            choices = []
            for rule in MODELS:
                h = rule.split("_")[-1]
                outcome = trade(m, schedule(r, h, getattr(r, h, None)), BASE)
                assert outcome["status"] == "filled" and outcome["parts"] == 1
                raw.append(outcome["net"] / outcome["lots"])
                exits.append(
                    int(0.01 * m.bars[r.asset]["v"][outcome["end"]] / 0.001 + 1e-10)
                )
                choices.append(schedule(r, h, getattr(r, h, None)))
            limits.append(exits)
            plans.append(choices)
            points.append(raw)
            entries.append(outcome["entry_px"])
            minsize.append(m.minimum(plan))
            caps.append(int(0.01 * m.bars[r.asset]["v"][r.t + 1] / 0.001 + 1e-10))
        for keys in [
            ["unit"],
            ["year"],
            ["quarter"],
            ["month"],
            ["month", "side", "asset"],
        ]:
            flags, nfree, flex = random_masks(u, keys, rng)
            net = simulate_mask(
                m,
                flags,
                np.asarray(points),
                u.price.values,
                np.asarray(minsize),
                np.asarray(entries),
                caps,
                np.asarray(limits),
                plans,
            )
            assert np.isfinite(net).all() and (net > -1000).all()
            samples = net[1:]
            reference = net[0]
            print(
                span,
                keys,
                nfree,
                flex,
                round(reference[2], 2),
                round(samples[:, 2].mean(), 2),
                flush=True,
            )
            mu = samples.mean(0)
            sd = samples.std(0)
            z = (reference - mu) / sd
            high = ((samples - mu) / sd).max(1)
            for i, rule in enumerate(MODELS):
                stored = checked[
                    (checked.period == span) & (checked.rule == rule)
                ].net.iloc[0]
                assert abs(stored - reference[i]) < 1e-7
                col = samples[:, i]
                output.append(
                    dict(
                        period=span,
                        rule=rule,
                        group="_".join(keys),
                        rep=SAMPLES,
                        signals=len(u),
                        keep=u.accept.sum(),
                        free_groups=nfree,
                        variable_signals=flex,
                        observed=reference[i],
                        mean=mu[i],
                        sd=sd[i],
                        p025=np.quantile(col, 0.025),
                        median=np.median(col),
                        p975=np.quantile(col, 0.975),
                        p_upper=(1 + (col >= reference[i] - 1e-10).sum())
                        / (1 + SAMPLES),
                        p_five=(1 + (high >= z[i] - 1e-10).sum()) / (1 + SAMPLES),
                    )
                )
    csv(output, "random_filter.csv")


def calibration(d, y):
    units = []
    for model in ["M2", "F"]:
        pred = d[model + "_bp"].values
        target = y.net_bp_4.values if model == "M2" else y.inc_bp.values
        for period in list(SPANS) + list(range(2023, 2027)):
            mask = (
                within(d, period)
                if isinstance(period, str)
                else d.date.str[:4] == str(period)
            )
            if period == 2026:
                mask = mask & (d.date < "2026-12-01")
            for view, take in [("raw", mask), ("accepted", mask & d.accept)]:
                if model == "M2" and view == "accepted":
                    continue
                for bucket, sel in [
                    ("all", take),
                    ("positive", take & (pred > 0)),
                    ("nonpositive", take & (pred <= 0)),
                    ("near_zero", take & (np.abs(pred) <= 5)),
                    ("over25", take & (pred > 25)),
                    ("under_minus25", take & (pred <= -25)),
                ]:
                    a = pred[sel]
                    b = target[sel]
                    if not len(a):
                        continue
                    record = dict(
                        model=model,
                        period=period,
                        view=view,
                        bin=bucket,
                        n=len(a),
                        forecast=a.mean(),
                        actual=b.mean(),
                        median=np.median(b),
                        positive=(b > 0).mean(),
                        mae=np.mean(abs(a - b)),
                        rmse=np.sqrt(np.mean((b - a) ** 2)),
                        r2_zero=1 - np.sum((a - b) ** 2) / np.sum(b**2),
                    )
                    if len(a) > 3:
                        record.update(
                            spearman=spearmanr(a, b).statistic,
                            correlation=np.corrcoef(a, b)[0, 1],
                            slope=np.polyfit(a, b, 1)[0],
                        )
                    units.append(record)
    csv(units, "calibration.csv")


def attribution(m, d, y):
    rows = []
    for span in SPANS:
        take = within(d, span)
        selected = d[take & d.accept]
        for hold in ("4", "7", "8", "dual", "F"):
            for name, part in [
                ("accepted", selected),
                ("rejected", d[take & ~d.accept]),
                ("all", d[take]),
            ]:
                plans = [
                    schedule(r, hold, getattr(r, hold, None)) for r in part.itertuples()
                ]
                t, _ = run(m, plans, risk=True)
                rows.append(dict(period=span, rule=hold, group=name, **stats(t, span)))
    csv(rows, "accepted_rejected.csv")
    impact = []
    for span in SPANS:
        take = within(d, span)
        for group, mask in [
            ("all", take),
            ("selected", take & d.accept),
            ("filtered_out", take & ~d.accept),
        ]:
            for rule in ["F", "dual"]:
                extend = d[rule].astype(bool)
                for choice in [False, True]:
                    subset = mask & (extend == choice)
                    z = y[subset]
                    delta = z.inc_bp
                    impact.append(
                        dict(
                            period=span,
                            group=group,
                            method=rule,
                            extend=choice,
                            count=len(z),
                            mean_increment=delta.mean(),
                            positive=(delta > 0).mean(),
                            median_increment=delta.median(),
                            early4=z.net_bp_4.mean(),
                            early=z.net_bp_early.mean(),
                            late=z.net_bp_8.mean(),
                            mean_effect_vs_eight=0 if choice else -delta.mean(),
                            effect_vs_eight_sum=0 if choice else -delta.sum(),
                        )
                    )
    csv(impact, "exit_decisions.csv")


def main():
    m = Market("gaps", want_spot=False)
    d = decisions()
    _, y = load()
    calibration(d, y)
    attribution(m, d, y)
    randomize(m, d)


if __name__ == "__main__":
    main()
