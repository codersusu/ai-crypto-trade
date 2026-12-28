"""Circular block uncertainty for the full registered rule family.

All strategies sharing a calendar get the same draws. Different full-sample
inceptions form separate groups with Bonferroni across the groups. Event days
are averaged before resampling; days without a signal do not become trades.
"""

from collections import defaultdict
import argparse
import numpy as np
import pandas as pd
from evaluate import periods, combine, write_csv
from signals import HORIZONS
from panel import CAL
from archive import CACHE

SEED = 2601
REPS = 5000
BLOCKS = (30, 90)
PERIODS = ("whole", "validation", "late")
ALPHA = 0.05


def block_sums(x, length, seed=SEED, nboot=REPS):
    """Draw circular segments, truncating only the last to exact calendar length."""
    n, k = x.shape
    assert 1 <= length <= n and np.isfinite(x).all()
    full, rem = divmod(n, length)
    rng = np.random.default_rng(seed)
    start = rng.integers(n, size=(nboot, full + int(rem > 0)))
    c = np.vstack([np.zeros((1, k)), np.concatenate([x, x[:length]], axis=0).cumsum(0)])
    out = np.zeros((nboot, k))
    for j in range(full):
        i = start[:, j]
        out += c[i + length] - c[i]
    if rem:
        i = start[:, full]
        out += c[i + rem] - c[i]
    return out


def bounds(point, boot, groups=1):
    """Max absolute standardized errors, 95% family coverage under the bootstrap.

    Empty event resamples retain missing values, never winners or cash trades.
    Groups are distinct sample calendars, not individual strategies.
    """
    valid = np.isfinite(boot).all(axis=1)
    if valid.mean() < 0.95:
        raise ValueError(f"Too few finite draws: {valid.mean()}")
    z = boot[valid]
    sd = z.std(axis=0, ddof=1)
    ok = sd > 1e-14
    dev = np.divide(z - point, sd, out=np.zeros_like(z), where=ok)
    crit = np.quantile(np.abs(dev).max(1), 1 - ALPHA / groups)
    low, high = np.quantile(z, [ALPHA / 2, 1 - ALPHA / 2], axis=0)
    return dict(
        point=point,
        low=low,
        high=high,
        simultaneous_low=point - crit * sd,
        simultaneous_high=point + crit * sd,
        sd=sd,
        critical=np.full(len(point), crit),
        draws=np.full(len(point), valid.sum()),
        degenerate=~ok,
    )


def inference(names):
    daily = combine("daily", names)
    event = pd.concat([pd.read_parquet(CACHE / f"eventday_{n}.parquet") for n in names])
    records = []
    for p in PERIODS:
        groups = defaultdict(list)
        for n in names:
            groups[periods(n)[p]].append(n)
        for (start, stop), members in groups.items():
            ds = CAL[start:stop]
            subset = daily[daily.period == p].pivot(
                index="date", columns="rule", values="nav"
            )
            nav = subset.loc[ds, members].values
            assert np.isfinite(nav).all() and (nav > 0).all()
            r = np.diff(np.log(np.vstack([np.full(len(members), 1000.0), nav])), axis=0)
            a = (
                event[event.period == p]
                .pivot(index="date", columns="rule", values="net")
                .reindex(index=ds, columns=members)
                .values
            )
            b = (
                event[event.period == p]
                .pivot(index="date", columns="rule", values="first")
                .reindex(index=ds, columns=members)
                .values
            )
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            w = np.isfinite(a).astype(float)
            active = w.sum(0) > 0
            for block in BLOCKS:
                drawn = block_sums(
                    np.hstack([r, np.nan_to_num(a), np.nan_to_num(b), w]), block
                )
                rb, ab, bb, wb = np.split(drawn, 4, axis=1)
                for metric, y, draws in [
                    ("account_cagr", r * 365, rb * 365 / len(r)),
                    ("event_net_bp", a, ab),
                    ("event_first_bp", b, bb),
                ]:
                    account = metric == "account_cagr"
                    keep = np.ones(len(members), bool) if account else active
                    if not keep.any():
                        continue
                    point = np.nanmean(y[:, keep], axis=0)
                    z = draws[:, keep]
                    if not account:
                        z = np.divide(
                            z,
                            wb[:, keep],
                            out=np.full_like(z, np.nan),
                            where=wb[:, keep] > 0,
                        )
                    outcome = bounds(point, z, groups=len(groups))
                    for j, i in enumerate(np.flatnonzero(keep)):
                        rec = dict(
                            rule=members[i],
                            period=p,
                            metric=metric,
                            block=block,
                            start=ds[0].date(),
                            end=ds[-1].date(),
                            days=len(ds),
                            observations=int(np.isfinite(y[:, i]).sum()),
                            groups=len(groups),
                            family=len(names),
                            within_group=len(members),
                        )
                        for k, v in outcome.items():
                            transform = k in (
                                "point",
                                "low",
                                "high",
                                "simultaneous_low",
                                "simultaneous_high",
                            )
                            rec[k] = np.expm1(v[j]) if account and transform else v[j]
                        records.append(rec)
    return pd.DataFrame(records)


def decisions(names, ci):
    cases = combine("scenarios", names).set_index(["rule", "period", "scenario"])
    resets = combine("restarts", names)
    rows = []
    for n in names:
        a = cases.loc[n, "whole", "base"]
        v = cases.loc[n, "validation", "base"]
        late = cases.loc[n, "late", "base"]
        z = cases.loc[n, "whole", "joint"]
        j = cases.loc[n, "late", "joint"]
        r = resets[resets.rule == n]
        risk = pd.concat(
            [cases.loc[n].xs("base", level="scenario"), r], ignore_index=True
        )
        adj = ci[(ci.rule == n) & (ci.period == "late") & (ci.metric == "account_cagr")]
        med = r.cagr.median()
        pos = a.positive_concentration
        net = a.profit_concentration
        eligible = bool(v.cagr > 0 and late.cagr > 0)
        costs = bool(z.cagr > 0 and j.cagr > 0)
        limits = bool((risk[["min_margin", "two_min", "all_min"]].min() > 0).all())
        target = bool(min(a.cagr, late.cagr, med) >= 0.5)
        concentration = bool(pos <= 0.25 and net <= 0.50)
        # Report both the main path and the worst observed independent restarts.
        dd = bool(a.drawdown <= 0.35 and late.drawdown <= 0.35)
        passed = eligible and costs and limits and target and concentration and dd
        rows.append(
            dict(
                rule=n,
                minutes=HORIZONS[n],
                days=int(a.days),
                full_cagr=a.cagr,
                full_final=a.final,
                full_dd=a.drawdown,
                full_intraday_dd=a.intraday_dd,
                validation=v.cagr,
                late=late.cagr,
                late_final=late.final,
                late_dd=late.drawdown,
                late_entry_days=late.entry_days,
                full_entries=a.entries,
                last_entry=a.last_entry,
                restarts=len(r),
                restart_positive=int((r.cagr > 0).sum()),
                restart_hits=int((r.cagr >= 0.5).sum()),
                restart_median=med,
                restart_p10=r.cagr.quantile(0.10),
                restart_p90=r.cagr.quantile(0.90),
                restart_best=r.cagr.max(),
                restart_worst=r.cagr.min(),
                restart_max_dd=r.drawdown.max(),
                restart_one_touch=int((r.one_min <= 0).sum()),
                restart_two_touch=int((r.two_min <= 0).sum()),
                restart_all_touch=int((r.all_min <= 0).sum()),
                restart_margin_touch=int((r.min_margin <= 0).sum()),
                worst_one=risk.one_min.min(),
                worst_two=risk.two_min.min(),
                worst_all=risk.all_min.min(),
                worst_margin=risk.min_margin.min(),
                full_joint=z.cagr,
                late_joint=j.cagr,
                late_fee_only=cases.loc[n, "late", "fee_only"].cagr,
                late_no_cost_first=cases.loc[n, "late", "idealized"].cagr,
                late_no_funding=cases.loc[n, "late", "zero"].cagr,
                full_net_bp=a.net_bp,
                full_breakeven_side_bp=a.breakeven_bps,
                late_net_bp=late.net_bp,
                late_breakeven_side_bp=late.breakeven_bps,
                lower30=adj.loc[adj.block == 30, "simultaneous_low"].iloc[0],
                upper30=adj.loc[adj.block == 30, "simultaneous_high"].iloc[0],
                lower90=adj.loc[adj.block == 90, "simultaneous_low"].iloc[0],
                upper90=adj.loc[adj.block == 90, "simultaneous_high"].iloc[0],
                positive_share=pos,
                net_share=net,
                positive_both=eligible,
                joint_positive=costs,
                target_50=target,
                drawdown_ok=dd,
                stresses_ok=limits,
                concentration_ok=concentration,
                numerical_gates=passed,
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-subset", nargs="+", choices=HORIZONS)
    names = p.parse_args().check_subset
    ci = inference(names or HORIZONS)
    decision = decisions(names or HORIZONS, ci)
    if not names:
        write_csv(ci, "intervals")
        write_csv(decision, "decision")
    print(
        decision[
            [
                "rule",
                "full_cagr",
                "validation",
                "late",
                "lower30",
                "upper30",
                "lower90",
                "upper90",
                "restart_positive",
                "numerical_gates",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
