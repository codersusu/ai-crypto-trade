"""One lower budget. No return-target leverage or ex-post change to selection."""

from dataclasses import replace

import numpy as np
import pandas as pd

from account import CASES, IDX, Book
from base import OUT, PERIODS, SRC, read, save
from increment import choices, runs
from later import scheduled


def risk_dates(b, rules):
    rows = []
    for rule in ["B2", "B36", "U36", "U36_range", "U_KEEP", "U_KEEP_range"]:
        ids = rules[rule]
        ids = ids[ids >= 0]
        for h in (4, 7, 8):
            full = b.path(ids, h)
            half = b.path(ids, h, replace(CASES["base"], budget=0.3))
            for nominal, v, other in [(0.6, full, half), (0.3, half, full)]:
                dd, closed = b.risk(ids, v)
                trough = int(dd.argmax())
                prior = int(np.argmax(v[:trough, IDX["high"]])) if trough else 0
                same = dd[trough] <= v[trough, IDX["local_dd"]] + 1.0e-12
                if same:
                    prior = trough
                row = dict(
                    rule=rule,
                    hours=h,
                    target=nominal,
                    dd=dd[trough],
                    flat=closed.max(),
                    within_day=same,
                    exposure=v[:, IDX["exposure"]].mean(),
                    more_than_other=(
                        v[:, IDX["exposure"]] > other[:, IDX["exposure"]] + 1e-10
                    ).sum(),
                    equal_quantity=(v[:, IDX["qty"]] == other[:, IDX["qty"]]).sum(),
                )
                for event, i in [("peak", prior), ("trough", trough)]:
                    row[event + "_date"] = b.x.date.iloc[ids[i]]
                    row[event + "_symbol"] = b.symbols[ids[i]]
                    for key in [
                        "high",
                        "low",
                        "before",
                        "after",
                        "qty",
                        "exposure",
                        "order",
                        "lots",
                        "ask",
                    ]:
                        row[event + "_" + key] = v[i, IDX[key]]
                        row[event + "_other_" + key] = other[i, IDX[key]]
                rows.append(row)
    save(pd.DataFrame(rows), OUT / "risk_path.csv")


def main():
    b = Book()
    rules = {k: b.picks[k].to_numpy() for k in b.picks.columns}
    rules.update(choices(b, read("risk_day", SRC)))
    risk_dates(b, rules)
    stress = {k: replace(CASES[k], budget=0.30) for k in ["base", "joint", "severe"]}
    save(runs(b, rules, PERIODS, stress), OUT / "half.csv.gz")
    x = read("later_opens", SRC)
    feat, p = scheduled(x)
    dec = Book(override=(x, feat, p, SRC / "later.npz"))
    dec_rules = {k: p[k].to_numpy() for k in p.columns}
    dec_rules.update(choices(dec, x))
    save(
        runs(
            dec, dec_rules, {"dec": (0, 27)}, {k: stress[k] for k in ["base", "joint"]}
        ),
        OUT / "half_later.csv",
    )


if __name__ == "__main__":
    main()
