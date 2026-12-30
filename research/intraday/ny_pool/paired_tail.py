"""Apply the registered deletion and restart diagnostics to the fallback rules."""

from dataclasses import replace

import numpy as np
import pandas as pd

from account import BASE, Book
from base import HOURS, OUT, SRC, read, save
from combined import removals
from increment import choices
from paired import CORE, MODES, censored, extend, primary
from same_side import daily_path, inputs


def check():
    b = Book()
    normal, direct, source = primary(b)
    flags = read("core_windows", SRC).set_index(["oid", "hours"]).truncated.to_dict()
    extend(source, flags)
    raw = {**inputs("expanded"), **source}
    p = b.picks[["B2"]].copy()
    a = choices(b, read("risk_day", SRC))
    for k in CORE[1:]:
        p[k] = a[k]
    rows = []
    with np.load(OUT / "paired_daily.npz") as reference:
        for mode in MODES:
            signed = mode == "direction"
            q = Book(
                override=(
                    b.x,
                    b.feat,
                    p,
                    SRC / ("direction_market.npz" if signed else "tape_market.npz"),
                )
            )
            main = direct if signed else normal
            case = replace(BASE, share=0.001 if mode == "tape" else 0.01)
            for rule in CORE:
                ids = q.select(rule, "all")
                for h in HOURS:
                    v, extra = daily_path(q, ids, h, case, raw, 500, core=main)
                    np.testing.assert_array_equal(
                        b.daily(ids, v), reference[f"all_{mode}_{rule}_{h}"]
                    )
                    for op, test, span, new, meta in removals(b, ids, v):
                        y, more = (
                            (v, extra)
                            if np.array_equal(new, ids)
                            else daily_path(q, new, h, case, raw, 500, core=main)
                        )
                        selected = new[: len(y)]
                        count = censored(main, selected, y, more, h, flags, True)
                        summary = b.summary(selected, y, span)
                        rows.append(
                            dict(
                                mode=mode,
                                rule=rule,
                                hours=h,
                                op=op,
                                test=test,
                                cap_in=count[0],
                                cap_out=count[1],
                                **meta,
                                **summary,
                            )
                        )
            print("extra concentration check", mode, len(rows), flush=True)
    ans = pd.DataFrame(rows)
    save(ans, OUT / "paired_sensitivity.csv.gz")
    print("truncated windows", ans[["cap_in", "cap_out"]].sum(), flush=True)


if __name__ == "__main__":
    check()
