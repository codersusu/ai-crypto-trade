"""Conditional extension with the previously unopened partial December file.

Uses the same signal, fixed December fees and cash accounting.
The ETH trading histories are already known; only the event direction/times
come from new rows. No live signal access is assumed.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
import numpy as np
import pandas as pd

from bars import single
from candidate_data import saved
from cascade_data import D1, END, SUB, VERSIONS, one
from cascade_events import book, episodic
from cascade_replay import CASES
from execution import grid
from market import Market, csv
from pressure import config
from promo_model import dated
from public_data import cal, funding, T, SRC, epoch_ms
from recipes import W
from research import stat
import tape

N = 19
TAG = "2026-12"
REPO, REV, _ = VERSIONS["fills"]
HREF = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/liquidations/liquidations_{TAG}.parquet"
METADATA = SimpleNamespace(
    period=TAG,
    url=HREF,
    bytes=26749296,
    sha256="61b75030292d7086fa2b739ede9c10265a55c0f1aa5014b317a594aa4ee19ff9",
)


def build(z, start, days):
    eth = z[z.coin.eq("ETH")].sort_values("minute")
    minute = eth.minute.to_numpy("i8") - start * 1440
    mask = (minute >= 0) & (minute < days * 1440)
    when, sign = episodic(minute[mask], eth.cash.to_numpy()[mask], 1_000_000, 60)
    take = when < days * 1440
    short = (when[take], sign[take])
    return short, book(short, False, 60, days * 1440)


def data(symbol):
    def days(kind):
        return np.vstack(
            [single(kind, symbol, str(d))[0] for d in cal(D1, tape.HOLD_STOP)]
        )

    # Only the previous minute is needed for sizing. Keep W as in grid().
    past = single("m1", symbol, "2026-11")[0]
    bars = days("m1")
    x = np.zeros((W + len(bars), bars.shape[1]))
    x[W - 1] = past[-1]
    x[W:] = bars
    r = funding(symbol, True)
    r["sec"] = (r.fundingTime - epoch_ms(D1)) // 1000
    assert len(r) == 81 and r.api_mark.gt(0).all()
    np.testing.assert_array_equal(r.sec, np.arange(0, len(bars) * 60, 28800))
    rates = r.assign(px=r.api_mark, hi=r.api_mark, lo=r.api_mark, proxy=False)
    s = saved()[1] if symbol == "ETHUSDC" else tape.load(symbol, TAG)
    assert len(s) == len(bars) * 60
    m = Market(symbol, x, days("mark1"), rates, None, None, None, s, None)
    y = grid(m)
    y[:, 2] = 20.0
    return s, y


def run():
    SUB.mkdir(parents=True, exist_ok=True)
    z, coverage, stats = one(METADATA)
    assert stats["last_ms"] >= epoch_ms(date(2026, 12, 20))
    assert stats["first_ms"] < epoch_ms(D1) + 86400000
    assert stats["duplicate"] == stats["overfill"] == stats["inconsistent"] == 0
    csv(pd.DataFrame([{**vars(METADATA), **stats}]), SRC / "pressure_dec.csv")
    csv(coverage[coverage.day < END + N], T / "pressure_dec_coverage.csv")
    (when, sign), plan = build(z, END, N)
    csv(pd.DataFrame(dict(minute=when, side=-sign)), T / "pressure_dec_events.csv")
    print("triggers", len(when), flush=True)
    output = []
    audits = []
    daily = []
    deals = []
    for symbol, bps in (("ETHUSDC", 4.0), ("ETHUSDT", 5.0)):
        s, y = data(symbol)
        for k in CASES:
            cfg, fee = config(np.full(len(y), bps), k)
            d, t, f, check = dated(plan, s, y, cfg, fee, 0, N)
            tag = dict(symbol=symbol, scenario=k)
            record = stat(d, t)
            assert np.isnan(record["cagr"])
            top = max((t.after - t.before).max(), 0.0) if len(t) else 0
            output.append(
                dict(
                    record,
                    **tag,
                    start=str(D1),
                    stop="2026-12-20",
                    events=len(when),
                    outside_top1=record["final"] - 1000 - top,
                )
            )
            audits.append(dict(**tag, **check))
            daily.append(
                d[["nav", "stress", "entries", "open", "turnover"]]
                .reset_index()
                .assign(**tag)
            )
            deals.append(t.assign(**tag))
    for k, out in (
        ("performance", pd.DataFrame(output)),
        ("accounting", pd.DataFrame(audits)),
        ("daily", pd.concat(daily, ignore_index=True)),
        ("trades", pd.concat(deals, ignore_index=True)),
    ):
        csv(out, T / f"pressure_dec_{k}.csv.gz")


if __name__ == "__main__":
    run()
