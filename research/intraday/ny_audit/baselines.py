"""Unscreened reconciliations. Model decisions use these complete raw labels."""

import numpy as np
import pandas as pd
from common import csv, T
from dataclasses import replace
from sim import BASE, Market, stats, run, confirmation, schedule, trade
from opportunities import raw, WINDOWS, within


def raw_labels(m, signals, c=BASE):
    items = []
    for r in signals.itertuples():
        perp, spot, extend = confirmation(m, r)
        row = dict(
            date=r.date,
            t=r.t,
            asset=r.asset,
            side=r.side,
            flow_perp=perp,
            flow_spot=spot,
            dual=int(extend),
        )
        for h in [4, 8, "early"]:
            z = trade(m, schedule(r, h), c, balance=c.initial)
            row.update(
                {
                    f"{k}_{h}": z.get(k, np.nan)
                    for k in [
                        "entry_ms",
                        "exit_ms",
                        "entry_px",
                        "exit_px",
                        "net_bp",
                        "gross",
                        "notional",
                        "funding",
                        "lots",
                        "status",
                    ]
                }
            )
        row["inc_bp"] = row["net_bp_8"] - row["net_bp_early"]
        assert row["lots_8"] == row["lots_early"] == row["lots_4"]
        items.append(row)
    return pd.DataFrame(items)


def accepted(d, rule):
    return d[d.accept] if rule.startswith("M2_") else d


def orders(data, rule, flag=None):
    key = rule.split("_")[-1]
    result = []
    for r in accepted(data, rule).itertuples():
        x = getattr(r, key, None) if flag is None else flag
        result.append(schedule(r, key, flag=x))
    return result


def prepare(m, d, mode):
    lab = raw_labels(m, d)
    csv(lab, "labels_" + mode + ".csv.gz")
    return d.merge(lab[["date", "dual"]], validate="one_to_one", on="date", sort=False)


def baseline():
    trials = []
    ledgers = []
    cash = []
    sensitivity = []
    d = raw()
    for mode in ["archive", "gaps", "days", "rest", "agg"]:
        full = mode in ("archive", "gaps")
        m = Market(mode, want_mark=full)
        x = (
            prepare(m, d, mode)
            if full
            else d.assign(dual=[int(confirmation(m, r)[2]) for r in d.itertuples()])
        )
        for name in WINDOWS:
            if name == "dec" and not full:
                continue
            u = x[within(x, name)]
            for rule in (
                [str(i) for i in range(1, 9)] + ["dual"]
                if full
                else ["4", "7", "8", "dual"]
            ):
                plans = orders(u, rule)
                primary = full and (rule in ["4", "7", "8", "dual"] or name == "late")
                z, e = run(m, plans, details=primary, risk=full)
                info = dict(data=mode, period=name, rule="raw_" + rule)
                trials.append(dict(**info, **stats(z, name)))
                if primary:
                    ledgers.append(z.assign(**info))
                    cash.append(e.assign(**info))
                if (name, rule) in [
                    ("all", "4"),
                    ("all", "7"),
                    ("all", "8"),
                    ("all", "dual"),
                    ("late", "4"),
                    ("late", "7"),
                    ("late", "8"),
                ]:
                    versions = {"normal": BASE}
                    if mode == "archive":
                        versions.update(
                            wait_entry=replace(BASE, enter_wait=1),
                            bad_zero_fill=replace(BASE, capacity="ignore"),
                        )
                    if mode == "gaps":
                        versions.update(
                            previous=replace(BASE, capacity="previous"),
                            price_before=replace(BASE, size="before"),
                            price_open=replace(BASE, size="open"),
                            no_minimum=replace(BASE, drop_minimum=True),
                            fractional=replace(BASE, fractional=True),
                            adjusted=replace(BASE, fee_on_adjusted=True),
                            no_funding=replace(BASE, pay=False),
                            mark_open=replace(BASE, mark="mark_open"),
                            mark_high=replace(BASE, mark="mark_high"),
                            mark_low=replace(BASE, mark="mark_low"),
                        )
                    for variant, c in versions.items():
                        y = z if c == BASE else run(m, plans, c)[0]
                        sensitivity.append(
                            dict(
                                **info,
                                variant=variant,
                                **stats(y, name),
                                qty_changed=int(
                                    (
                                        abs(z.lots * z.step - y.lots * y.step) > 1e-8
                                    ).sum()
                                ),
                            )
                        )
        print(mode, len(trials), flush=True)
        del m
    csv(trials, "raw_runs.csv")
    csv(pd.concat(ledgers, ignore_index=True), "raw_trades.csv.gz")
    csv(pd.concat(cash, ignore_index=True), "raw_events.csv.gz")
    csv(sensitivity, "sizing.csv")
    x = pd.read_csv(T / "raw_runs.csv")
    print(
        x.loc[
            (x.data == "gaps") & (x.period == "all"),
            ["rule", "trades", "net", "mtm_dd", "dd", "mark_dd", "print_dd"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    baseline()
