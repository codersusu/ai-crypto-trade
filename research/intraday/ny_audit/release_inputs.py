"""Small public inputs sufficient for the independent, offline account check.

Archive references, not private account data. Keep minute timestamps separate
from execution decisions. Flat or stale quote rows remain explicit rejections.
"""

import numpy as np
from common import csv
from opportunities import raw
from sim import Market, MARK_OFFSET, when


def main():
    m = Market("gaps")
    marks = []
    flow = []
    quotes = []
    selected = raw()
    for r in selected.itertuples():
        s = r.asset
        a = m.bars[s]
        b = m.spot[s]
        row = dict(date=r.date, asset=s)
        for k in range(1, 487):
            row[f"k{k}"] = m.mark[s]["c"][r.t + k - MARK_OFFSET]
        marks.append(row)
        f = dict(date=r.date, asset=s, direction=r.side)
        for key, data in [("perp", a), ("spot", b)]:
            v = data["q"][r.t + 1 : r.t + 241]
            q = data["Q"][r.t + 1 : r.t + 241]
            f.update(
                {
                    key + "_complete": bool(np.isfinite(v + q).all() and (v > 0).all()),
                    key + "_turnover": v.sum(),
                    key + "_buy": q.sum(),
                }
            )
        flow.append(f)
        baseline = {1, 6, 242, 247, 252}
        for h in range(60, 481, 60):
            baseline.update([h + 1, h + 6])
        for offset in sorted(baseline):
            t = r.t + offset
            quotes.append(
                dict(
                    date=r.date,
                    asset=s,
                    signal_ms=when(r.t),
                    offset=offset,
                    open=a["o"][t],
                    volume=a["v"][t],
                )
            )
    csv(marks, "replay_marks.csv.gz")
    csv(quotes, "replay_prices.csv.gz")
    csv(flow, "replay_flows.csv.gz")
    print("cuts", len(marks), len(quotes), len(flow), flush=True)


if __name__ == "__main__":
    main()
