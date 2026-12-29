"""One documented promotion, not a reconstruction of a user's discounts."""

from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd
import spot
from public_data import SPOT_WARM, D0, T
from bars import minute

START = (date(2022, 7, 8) - D0).days * 1440 + 14 * 60
END = (date(2023, 3, 22) - D0).days * 1440
PRE = (D0 - SPOT_WARM).days * 1440


def fee(symbol, minute_i, promotion=True):
    if promotion and symbol == "BTCUSDT" and START <= minute_i < END:
        return 0.0
    return 0.001


def corrected():
    x, _ = minute(spot.S, "spot")
    buy, sell = spot.inputs(x)
    prior = pd.read_csv(T / "spot.csv", dtype={"period": str})
    changes = []
    trades = []
    for name, (a, b) in spot.intervals(False).items():
        for rule in spot.WEIGHTS:
            for case in spot.CASES:
                old = prior[
                    (prior.period == name)
                    & (prior.rule == rule)
                    & (prior.scenario == case)
                ].iloc[0]
                fixed = spot.execute(x, buy, sell, a, b, rule, case)
                assert abs(fixed[2]["cash"] - old.cash) < 1e-6

                def callback(i):
                    return fee(spot.S, i - PRE)

                ev, tr, res = spot.execute(
                    x, buy, sell, a, b, rule, case, fee_at=callback
                )
                meta = dict(period=name, rule=rule, scenario=case)
                row, _ = spot.summarize(meta, ev, tr, res, x, a, b)
                waived = [e for e in ev if START <= e[0] - PRE < END]
                for i, q, delta, p, px, cost, sig, no in ev:
                    assert abs(delta + q * px * spot.STEP + cost) < 1e-8
                    assert abs(cost - abs(q * px) * spot.STEP * callback(i)) < 1e-8
                    trades.append(
                        dict(
                            **meta,
                            pair=no,
                            signal=spot.fmt(sig),
                            fill=spot.fmt(i),
                            units=q,
                            amount=delta,
                            reference=p,
                            px=px,
                            fee=cost,
                        )
                    )
                if not waived:
                    assert abs(row["cash"] - old.cash) < 1e-6
                changes.append(
                    dict(
                        **row,
                        old=old.cash,
                        delta=row["cash"] - old.cash,
                        free=len(waived),
                        direct=sum(
                            abs(e[1] * e[4]) * spot.STEP * spot.FEE for e in waived
                        ),
                    )
                )
    assert np.isfinite([r["cash"] for r in changes]).all()
    spot.save(changes, "spot_promo.csv")
    spot.save(trades, "spot_promo_ledger.csv.gz")


if __name__ == "__main__":
    corrected()
