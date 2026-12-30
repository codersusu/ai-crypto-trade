"""Compare against transcribed aggregate targets, never use as model inputs."""

from functools import lru_cache
import argparse
import numpy as np
import pandas as pd
from common import SRC, T, csv
from opportunities import WINDOWS
from december import LISTED, KEY


@lru_cache(maxsize=None)
def table(name):
    return pd.read_csv(T / name, float_precision="round_trip")


def only(x, **filters):
    valid = np.ones(len(x), dtype=bool)
    for k, v in filters.items():
        valid &= x[k].to_numpy() == v
    item = x[valid]
    if len(item) != 1:
        raise ValueError((filters, len(item)))
    return item.iloc[0]


def scale(r, x):
    return float(x) * (100 if r.unit == "percent" else 1)


def collect(r):
    if r.venue == "binance":
        if r.metric == "train":
            value = only(table("windows_gaps.csv"), model="M2", month="2026-12").n
            yield "train_window", value, "windows_gaps.csv"
        elif r.case == "take_profit":
            q = table("take_profit.csv")
            for z in q[
                (q.period == r.period) & (q.rule == r.rule) & (q.method != "none")
            ].itertuples():
                yield "tp_" + z.method, z.net, "take_profit.csv"
        else:
            model = r.rule.startswith("M2")
            src = "performance.csv" if model else "raw_runs.csv"
            for mode in ("archive", "gaps"):
                kwargs = dict(data=mode, period=r.period, rule=r.rule)
                if model:
                    kwargs["case"] = "base"
                row = only(table(src), **kwargs)
                yield mode, row[r.metric], src
        return
    key = "dec_" + r.venue + "_"
    model = r.rule.startswith("M2")
    if r.metric == "days_seen":
        yield "raw", len(table(key + "calendar.csv")), key + "calendar.csv"
        return
    for selection in ["own", "listed"] if model else ["raw"]:
        if r.metric == "unavailable_oi":
            name = key + "scores.csv"
            z = table(name)
            value = (
                z.loc[z.accept if selection == "own" else z.given, "oi"].isna().sum()
            )
        elif r.metric == "key_trade":
            name = key + "trades.csv.gz"
            value = only(
                table(name), selection=selection, rule=r.rule, case=r.case, date=KEY
            ).net
        else:
            name = key + "performance.csv"
            value = only(table(name), selection=selection, rule=r.rule, case=r.case)[
                r.metric
            ]
        yield selection, value, name
    if (
        r.venue == "okx"
        and r.rule in ["M2_dual", "M2_F"]
        and r.case in ("base", "joint")
    ):
        name = "dec_okx_possibilities.csv"
        f = table(name)
        field = {"key_trade": "key"}.get(r.metric, r.metric)
        if r.rule == "M2_F":
            # Constraints on an already observed result. Cannot validate F.
            base = f[(f.case == "base") & (f.net.round(2) == 10.99)]
            stress = f[(f.case == "joint_moving") & (f.net.round(2) == -7.09)]
            options = set(base["flags"]) & set(stress["flags"])
            assert len(options) == 1
            code = next(iter(options))
            case = "base" if r.case == "base" else "joint_moving"
            yield "implied_exit_only", only(f, flags=code, case=case)[field], name
        elif r.case == "joint":
            yield (
                "listed_moving",
                only(f, flags=f.dual_moving.iloc[0], case="joint_moving")[field],
                name,
            )


def label(r, variant):
    if variant == "implied_exit_only":
        return "outcome_constraint"
    if variant.startswith("listed"):
        return "conditional_on_selection"
    if variant.startswith("tp_"):
        return "unspecified_stop"
    if r.metric == "train":
        return "sample_count"
    if r.rule.startswith("M2"):
        return "independent_model"
    return "raw_reconstruction"


def main(partial=False):
    claims = pd.read_csv(SRC / "claims.csv", float_precision="round_trip")
    assert len(claims) == 74 and not claims.duplicated().any()
    rows = []
    for i, r in enumerate(claims.itertuples(index=False)):
        if partial and r.venue == "gate":
            continue
        a, b = WINDOWS[r.period]
        days = (pd.Timestamp(b) - pd.Timestamp(a)).days
        for variant, value, origin in collect(r):
            figure = scale(r, value)
            gap = figure - r.target
            same = abs(gap) < (0.005 - 1e-10 if r.unit != "n" else 1e-9)
            extra = {}
            if r.metric == "net" and r.period != "dec":
                extra["claimed_cagr"] = (1 + r.target / 1000) ** (365 / days) - 1
                extra["replay_cagr"] = (1 + figure / 1000) ** (365 / days) - 1
            rows.append(
                dict(
                    claim=i + 1,
                    **r._asdict(),
                    variant=variant,
                    actual=figure,
                    difference=gap,
                    rounds_equal=same,
                    evidence=label(r, variant),
                    file=origin,
                    days=days,
                    **extra,
                )
            )
    z = pd.DataFrame(rows)
    print(
        z.groupby(["venue", "variant"]).rounds_equal.agg(["sum", "count"]).to_string(),
        flush=True,
    )
    mask = (z.variant == "gaps") & (z.evidence == "raw_reconstruction")
    assert z[mask].rounds_equal.all()
    signals = []
    for v in ["okx", "bitget", "gate"]:
        if partial and v == "gate":
            continue
        x = table("dec_" + v + "_scores.csv")
        assert set(LISTED).issubset(set(x.date))
        for r in x.itertuples():
            pair = LISTED.get(r.date)
            signals.append(
                dict(
                    venue=v,
                    date=r.date,
                    in_attachment=pair is not None,
                    documented_for_venue=v == "okx",
                    reported_asset=pair[0] if pair else None,
                    reported_side=pair[1] if pair else None,
                    asset=r.asset,
                    side=r.side,
                    signal_agrees=pair == (r.asset, r.side) if pair else None,
                    raw_return=r.r,
                    M2_bp=r.M2_bp,
                    accepted=r.accept,
                    dual=r.dual,
                    F_bp=r.F_bp,
                    F=r.F,
                    selection_agrees=(pair is not None) == r.accept,
                    missing_oi=pd.isna(r.oi),
                )
            )
    if not partial:
        csv(z, "reconciliation.csv")
        csv(signals, "december_dates.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    main(p.parse_args().partial)
