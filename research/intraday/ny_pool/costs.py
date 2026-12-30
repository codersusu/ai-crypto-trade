"""Vary historical fee assumptions and reduce the budget on fixed decisions."""

from dataclasses import replace

import numpy as np
import pandas as pd

from account import BASE, CASES, Book
from base import HOURS, OUT, PERIODS, SRC, read, save
from increment import choices
from paired import CORE, EXPANDED, primary, censored, extend
from same_side import daily_path, inputs

CASES_COST = {
    "4+3": replace(BASE, fee=4),
    "4.5+3": replace(BASE, fee=4.5),
    "5+3": BASE,
    "5+7": CASES["c12"],
    "10+6": CASES["c16"],
    "30pct": replace(BASE, budget=0.3),
    "30pct_c16": replace(CASES["c16"], budget=0.3),
    "no_funding": CASES["nofund"],
}


def study(mode):
    b = Book()
    p = b.picks[["B2", "B36", "U36"]].copy()
    a = choices(b, read("risk_day", SRC))
    for k in (*CORE[1:], "U36_range"):
        p[k] = a[k]
    if mode == "direction":
        active = Book(override=(b.x, b.feat, p, SRC / "direction_market.npz"))
        _, direct, raw = primary(b)
        expanded = inputs("expanded")
        paired = {**expanded, **raw}
        flags = (
            read("core_windows", SRC).set_index(["oid", "hours"]).truncated.to_dict()
        )
        extend(paired, flags)
    out = []
    for rule in (*EXPANDED, *CORE):
        is_core = rule in CORE
        schedule = p[rule].to_numpy()
        for period in PERIODS:
            ids = b.select(schedule[schedule >= 0], period)
            for h in HOURS:
                for name, case in CASES_COST.items():
                    limited = (0, 0)
                    if mode == "minute":
                        v = b.path(ids, h, case)
                    else:
                        v, more = daily_path(
                            active,
                            ids,
                            h,
                            replace(case, share=0.01),
                            paired if is_core else expanded,
                            500,
                            core=direct if is_core else None,
                        )
                        limited = censored(direct, ids, v, more, h, flags, is_core)
                    assert len(ids) == len(v)
                    info = b.summary(ids, v, period)
                    out.append(
                        dict(
                            mode=mode,
                            rule=rule,
                            period=period,
                            hours=h,
                            case=name,
                            fee=case.fee,
                            slip=case.friction,
                            budget=case.budget,
                            cap_in=limited[0],
                            cap_out=limited[1],
                            **info,
                        )
                    )
        print(mode, rule, len(out), flush=True)
    return pd.DataFrame(out)


def check(x):
    cols = ["mode", "rule", "period", "hours", "case"]
    minutes = pd.concat([read("performance"), read("add")], ignore_index=True).assign(
        mode="minute"
    )
    direction = read("paired_accounts").query("mode=='direction'")
    before = pd.concat([minutes, direction], ignore_index=True)
    compare = x[x.case.isin(["5+3", "10+6"])].copy()
    compare["case"] = compare.case.map({"5+3": "base", "10+6": "c16"})
    full = compare.merge(before, on=cols, validate="one_to_one")
    assert len(full) == len(compare)
    for var in ["ending", "trades", "dd", "gross", "funding", "friction", "commission"]:
        np.testing.assert_allclose(
            full[var + "_x"], full[var + "_y"], rtol=0, atol=1e-6
        )


if __name__ == "__main__":
    data = pd.concat([study("minute"), study("direction")], ignore_index=True)
    check(data)
    save(data, OUT / "costs.csv.gz")
    print("limited", data[["cap_in", "cap_out"]].sum())
