"""Monthly re-entry with the same initial cash, including capacity and rounding."""

from dataclasses import replace

import numpy as np
import pandas as pd

from account import CASES, IDX, Book
from base import CAL, HOURS, OUT, SRC, read, save
from increment import choices
from paired import CORE, EXPANDED, censored, extend, primary
from same_side import daily_path, inputs

SIZES = (365, 730)
SPECS = ("base", "c16")


def run():
    b = Book()
    _, direct, source = primary(b)
    flags = read("core_windows", SRC).set_index(["oid", "hours"]).truncated.to_dict()
    extend(source, flags)
    expanded = inputs("expanded")
    merged = {**expanded, **source}
    p = b.picks[["B2", "U36", "B36"]].copy()
    a = choices(b, read("risk_day", SRC))
    for k in (*CORE[1:], "U36_range"):
        p[k] = a[k]
    q = Book(override=(b.x, b.feat, p, SRC / "direction_market.npz"))
    dates = CAL.strftime("%Y-%m-%d").to_numpy()
    rows = []
    for rule in (*CORE, *EXPANDED):
        route = rule in CORE
        for start in np.flatnonzero(CAL.day == 1):
            lengths = [size for size in SIZES if start + size <= len(CAL)]
            if not lengths:
                continue
            ids = q.select(rule, (start, start + max(lengths)))
            for h in HOURS:
                for name in SPECS:
                    c = CASES[name]
                    minute = b.path(ids, h, c)
                    tape, more = daily_path(
                        q,
                        ids,
                        h,
                        replace(c, share=0.01),
                        merged if route else expanded,
                        500,
                        core=direct if route else None,
                    )
                    assert len(tape) == len(ids) or tape[-1, IDX["bankrupt"]]
                    assert censored(
                        direct, ids[: len(tape)], tape, more, h, flags, route
                    ) == (0, 0)
                    # Identical starting capital and sequence for the first 365 days.
                    # Neither orders nor their fills refer to the end of the window.
                    for size in lengths:
                        span = (start, start + size)
                        count = int(np.searchsorted(b.days[ids], span[1]))
                        for mode, values in [("minute", minute), ("direction", tape)]:
                            v = values[:count]
                            stats = b.summary(ids[: len(v)], v, span)
                            rows.append(
                                dict(
                                    rule=rule,
                                    hours=h,
                                    mode=mode,
                                    case=name,
                                    start=dates[start],
                                    end=dates[span[1] - 1],
                                    **stats,
                                )
                            )
        print("restarts", rule, len(rows), flush=True)
    data = pd.DataFrame(rows)
    check(data)
    save(data, OUT / "rolling.csv.gz")


def check(data):
    keys = ["rule", "hours", "start", "end", "days"]
    controls = data.query("mode=='minute' & case=='base'").merge(
        read("restarts"), on=keys, validate="1:1"
    )
    assert set(controls.rule) == {"B2", "U36", "B36"}
    assert len(controls) * 8 * 4 == len(data) * 3
    for col in [
        "ending",
        "trades",
        "dd",
        "cagr",
        "funding",
        "gross",
        "commission",
        "friction",
    ]:
        np.testing.assert_allclose(
            controls[col + "_x"], controls[col + "_y"], rtol=0, atol=1.0e-6
        )
    for (mode, rule, h, c), g in data.groupby(["mode", "rule", "hours", "case"]):
        for size in SIZES:
            p = g[g.days == size]
            start = np.flatnonzero(
                (CAL.day == 1) & (np.arange(len(CAL)) + size <= len(CAL))
            )
            assert np.array_equal(p.start, CAL[start].strftime("%Y-%m-%d"))
            assert np.array_equal(p.end, CAL[start + size - 1].strftime("%Y-%m-%d"))
    print(data.groupby(["mode", "case", "days"]).size())
    print("bankrupt", data.bankrupt.sum())


if __name__ == "__main__":
    run()
