"""Direct matched-clock contrasts against the adapted 15-minute breakout.

Block days are shared within period by all contrasts. The old published
per-asset accounts use quite different barriers and sizes and are not pooled.
"""

import numpy as np
import pandas as pd
from common import T, csv
from opportunities import WINDOWS
from inference import sampled_sums, simultaneous, LENGTHS, SAMPLES, SEED


def main():
    all_trades = pd.read_csv(T / "matched_trades.csv.gz", float_precision="round_trip")
    forecasts = pd.read_csv(T / "model_trades.csv.gz", float_precision="round_trip")
    forecasts = forecasts[(forecasts["case"] == "base") & (forecasts.data == "gaps")]
    counter = pd.read_csv(T / "matched.csv.gz", float_precision="round_trip")
    counter = counter[(counter.asset == "picked") & (counter.subset == "both")]
    records = []
    for i, period in enumerate(["all", "early", "test", "test_early", "late"]):
        idx = pd.date_range(*WINDOWS[period], inclusive="left").strftime("%Y-%m-%d")
        x = all_trades[all_trades.period == period]
        y = forecasts[forecasts.period == period]

        def series(z):
            assert z.date.is_unique and z.status.eq("filled").all()
            return (
                np.log(z.after / z.before).set_axis(z.date).reindex(idx, fill_value=0)
            )

        data = {}
        for hours in [4, 8]:
            paths = {}
            for name in ("orb", "momentum"):
                t = x[(x.hold == hours) & (x.rule == name)]
                value = counter[
                    (counter.period == period)
                    & (counter.hold == hours)
                    & (counter.rule == name)
                ].net.item()
                assert abs(t.net.sum() - value) < 1e-6
                paths[name] = series(t)
            if len(y):
                paths["M2"] = series(y[y.rule == "M2_" + str(hours)])
            for label, ret in paths.items():
                if label != "orb":
                    data[hours, label] = ret - paths["orb"]
        a = np.array([v.to_numpy() for v in data.values()]).T
        obs = a.sum(0) * 365 / len(a)
        for length in LENGTHS:
            rng = np.random.default_rng(SEED + 13579 + length + 100 * i)
            draws = sampled_sums(a, length, rng, SAMPLES) * 365 / len(a)
            for (hours, label), s in zip(data, simultaneous(obs, draws), strict=True):
                records.append(
                    dict(
                        period=period,
                        hold=hours,
                        signal=label,
                        block=length,
                        controls=len(data),
                        **s,
                        ratio=np.expm1(s["value"]),
                        ratio_low=np.expm1(s["low"]),
                        ratio_high=np.expm1(s["high"]),
                        ratio_sim_low=np.expm1(s["sim_low"]),
                        ratio_sim_high=np.expm1(s["sim_high"]),
                    )
                )
    csv(records, "matched_tests.csv")
    v = pd.DataFrame(records)
    print(
        v.loc[
            v.block == 30,
            [
                "period",
                "signal",
                "hold",
                "ratio",
                "ratio_sim_low",
                "ratio_sim_high",
                "p_adjusted",
            ],
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
