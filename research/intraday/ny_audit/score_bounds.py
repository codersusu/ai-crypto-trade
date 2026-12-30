"""What deviations of M2 scores could explain the published aggregates?

Holds the 385 raw entry candidates, exit rule, lot rounding, prices and fees
fixed. This is a feasibility *outer* bound, not a reconstruction of forecasts.
No value-maximizing decisions or alternative trading rules are exported.
"""

from math import floor
from itertools import accumulate
import numpy as np
import pandas as pd
from common import T, SRC, csv

COUNTS = {"test_early": 61, "late": 118}
BANDS = [0, 1, 2, 5, 10, 20]


def step_interval(a, b, cost, delta):
    """Enclose x + floor(x / cost) * delta for x in [a,b].

    The function has slope 1 between jumps. If delta is negative, the first
    right limit and last left limit at a jump may also be extrema. Both limit
    sequences increase since cost+delta>0. Pad outward for float uncertainty.
    """
    assert cost + delta > 0 and b >= a > 0
    left = floor(a / cost + 1e-10)
    right = floor(b / cost + 1e-10)
    lo = a + left * delta
    hi = b + right * delta
    if left != right and delta < 0:
        lo = min(lo, (left + 1) * (cost + delta))
        hi = max(hi, right * cost + (right - 1) * delta)
    eps = 1e-7
    return lo - eps, hi + eps


def extend(z, k, a, b):
    if k in z:
        a = min(a, z[k][0])
        b = max(b, z[k][1])
    z[k] = (a, b)


def reachable(start, items, count, band):
    if start is None:
        return None
    d = {0: start}
    scores = [r.M2_bp for r in items]
    max_left = list(accumulate([int(x > -band) for x in reversed(scores)], initial=0))[
        ::-1
    ]
    min_left = list(accumulate([int(x > band) for x in reversed(scores)], initial=0))[
        ::-1
    ]
    for i, r in enumerate(items):
        state = {}
        must = r.M2_bp > band
        can = r.M2_bp > -band
        lo = count - max_left[i + 1]
        hi = count - min_left[i + 1]
        for j, (a, b) in d.items():
            if not must and lo <= j <= hi:
                extend(state, j, a, b)
            if can and lo <= j + 1 <= hi:
                cost = r.reference * r.step / 0.6
                # Check that *all* potential quantities can trade at the
                # same price. Otherwise these bounds would be unjustified.
                small = floor(a / cost + 1e-10) * r.step
                big = floor(b / cost + 1e-10) * r.step
                assert small * min(r.reference, r.entry_px) >= r.minimum, (r.date, a)
                assert big <= min(r.volume, r.exit_volume) * 0.01 + 1e-11, (r.date, b)
                assert r.parts == 1 and r.wait_out == 0
                low, high = step_interval(a, b, cost, r.net / r.lots)
                extend(state, j + 1, low, high)
        d = state
    return d.get(count)


def data():
    x = pd.read_csv(T / "raw_trades.csv.gz", float_precision="round_trip")
    x = x[(x.data == "gaps") & (x.period == "test")].copy()
    y = pd.read_csv(T / "raw_events.csv.gz", float_precision="round_trip")
    y = y[(y.data == "gaps") & (y.period == "test") & (y.action == "close")]
    x = x.merge(
        y[["date", "rule", "volume"]].rename(columns={"volume": "exit_volume"}),
        on=["date", "rule"],
        validate="one_to_one",
    )
    f = pd.read_csv(T / "predictions_gaps.csv.gz", float_precision="round_trip")
    return x.merge(f[["date", "M2_bp"]], on="date", validate="many_to_one")


def check_rule(z, rule, targets):
    early = list(z[z.date < "2025-01-01"].itertuples())
    late = list(z[z.date >= "2025-01-01"].itertuples())
    result = []
    assert len(early) == 166 and len(late) == 219
    split = early, late
    n, m = COUNTS.values()
    for band in BANDS:
        initial = (1000, 1000)
        prefix = reachable(initial, early, n, band)
        suffix = reachable(initial, late, m, band)
        combined = reachable(prefix, late, m, band)
        for period, items, k, bound in [
            ("test_early", split[0], n, prefix),
            ("late", split[1], m, suffix),
            ("test", early + late, n + m, combined),
        ]:
            if (period, rule) not in targets:
                continue
            claim = targets[period, rule]
            scores = np.array([r.M2_bp for r in items])
            low, high = (x - 1000 for x in bound) if bound else (np.nan, np.nan)
            result.append(
                dict(
                    period=period,
                    rule=rule,
                    band_bp=band,
                    opportunities=len(scores),
                    own=int((scores > 0).sum()),
                    required=k,
                    guaranteed=int((scores > band).sum()),
                    possible=int((scores > -band).sum()),
                    infimum_for_count_bp=max(0.0, -np.sort(scores)[-k]),
                    split_counts_feasible=bound is not None,
                    lower_net=low,
                    upper_net=high,
                    reported=claim,
                    excluded=(not bound) or high < claim - 0.005 or low > claim + 0.005,
                )
            )
    return result


def main():
    c = pd.read_csv(SRC / "claims.csv")
    targets = {
        (r.period, r.rule): r.target
        for r in c.itertuples()
        if r.venue == "binance" and r.metric == "net" and r.case == "base"
    }
    a = data()
    result = []
    for rule in ["M2_4", "M2_7", "M2_8", "M2_dual"]:
        z = a[a.rule == rule.replace("M2", "raw")].sort_values("date")
        result.extend(check_rule(z, rule, targets))
    d = pd.DataFrame(result)
    csv(d, "score_bounds.csv")
    print(
        d[(d.band_bp >= 5) & (d.rule.isin(["M2_8", "M2_dual"]))]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
