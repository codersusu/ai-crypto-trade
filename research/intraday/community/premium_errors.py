"""Magnitude and decision impact of preliminary premium values.

Post-hoc descriptive audit. No trade or rule is selected using the outcomes.
"""

import pandas as pd
from public_data import T
from market import csv


def visible_at_deadline(sample, lag, outbound):
    ok = sample[sample.delay.between(0, lag - outbound)]
    key = ["boundary", "symbol"]
    rows = ok[ok.visible == 1].sort_values("recv").drop_duplicates(key, keep="last")
    closed = (
        ok[ok.recognized == 1].sort_values("recv").drop_duplicates(key, keep="last")
    )
    delta = rows.average_delta_bp.abs()
    return dict(
        n=len(sample[key].drop_duplicates()),
        visible=len(rows),
        confirmed=len(closed),
        revised=int((rows.revisions > 0).sum()),
        revised_after_confirmation=int((closed.revisions > 0).sum()),
        triggered=int((rows.live_rule != 0).sum()),
        settled_signal=int((rows.final_rule != 0).sum()),
        differs=int((rows.live_rule != rows.final_rule).sum()),
        median_bp=delta.median(),
        p95_bp=delta.quantile(0.95),
        max_bp=delta.max(),
        over_1=int((delta > 1).sum()),
        over_5=int((delta > 5).sum()),
    )


def main():
    out = []
    base = pd.read_csv(T / "premium_requests.csv.gz")
    more = pd.read_csv(T / "premium_extra_requests.csv.gz")
    supplied = [
        ("primary", 5, base, [2000, 10000, 62000, 122000]),
        (
            "additional",
            1,
            more[more.interval == 1],
            [10000, 20000, 30000, 45000, 62000],
        ),
        (
            "additional",
            5,
            more[more.interval == 5],
            [10000, 20000, 30000, 45000, 62000],
        ),
    ]
    for schedule, period, sample, lags in supplied:
        for clock, chosen in (
            ("five", sample),
            ("quarter", sample[sample.quarter == 1]),
        ):
            for group, data in (
                ("all", chosen),
                ("ranks", chosen[~chosen.symbol.isin(["ETHUSDT", "BTCUSDT"])]),
            ):
                for lag in lags:
                    for delay in (100, 500):
                        out.append(
                            dict(
                                schedule=schedule,
                                interval=period,
                                clock=clock,
                                group=group,
                                lag=lag,
                                outbound=delay,
                                **visible_at_deadline(data, lag, delay),
                            )
                        )
    csv(pd.DataFrame(out), T / "premium_errors.csv")


if __name__ == "__main__":
    main()
