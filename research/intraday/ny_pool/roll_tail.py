"""Trace all account exhaustion events in the restart study to minute marks."""

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from account import CASES, IDX, Book
from base import CAL, OUT, SRC, opens, read, save
from same_side import daily_path, inputs
from ticket_check import mark_streams, printed

DATE = "2026-10-26"
OID = 54606


def fetch():
    from holes import file

    a = opens().loc[OID]
    assert (a.symbol, a.date) == ("Q", DATE)
    # Check opening continuity and raw prices every minute up to the planned exit.
    obs, meta = file(a, "trades", a.t + np.arange(-35, 482))
    save(pd.DataFrame([meta]), SRC / "q_trades.csv")
    save(
        pd.DataFrame([dict(offset=m - a.t, **data) for m, data in sorted(obs.items())]),
        SRC / "q_minutes.csv.gz",
    )
    print(meta)


def audit():
    b = Book()
    args = (b.x, b.feat, b.picks[["B36", "U36"]])
    ref = Book(override=(*args, SRC / "tape_market.npz"))
    active = Book(override=(*args, SRC / "direction_market.npz"))
    marks = mark_streams(ref)[OID]
    tape = inputs("expanded")
    with np.load(SRC / "expanded_slices.npz") as f:
        independent = printed({(OID, 0): f[f"{OID}_h0"]}, 500)
    row = b.x.loc[OID]
    assert row.symbol == "Q" and row.date == DATE and row.step == 1 and row.ret < 0
    day = read("q_minutes", SRC).set_index("offset")
    assert np.array_equal(day.index, np.arange(-35, 482))
    assert day.c.at[-31] == row.start and day.c.at[-1] == row.close
    results = read("rolling")
    bust = results[results.bankrupt > 0]
    assert len(bust) == 4 and bust.dd_day.eq(DATE).all()
    assert bust.rule.eq("B36").all() and bust["mode"].eq("direction").all()
    assert bust.hours.eq(8).all() and bust.ending.eq(0).all()
    pos = active.index[OID]
    k = np.arange(1, 481)
    high = marks[k, 1]
    close = marks[k, 2]
    base = pd.Timestamp(DATE, tz="UTC") + pd.Timedelta(minutes=int(row.t))
    flow = np.zeros(len(k))
    for j in range(60, 481, 60):
        event = active.fund[active.hours[pos] + j // 60]
        if event[5] > 0:
            flow[j - 1] = event[0] * event[2]
    summed = flow.cumsum()

    def first(mask):
        if not mask.any():
            return ""
        return (
            base + pd.Timedelta(minutes=int(k[np.flatnonzero(mask)[0]]))
        ).isoformat()

    logs = []
    for start, cost in [*zip(bust.start, bust.case), ("2021-01-01", "base")]:
        lo = int(CAL.get_loc(start))
        hi = int(CAL.get_loc(DATE)) + 1
        ids = active.select("B36", (lo, hi))
        assert ids[-1] == OID
        cfg = replace(CASES[cost], share=0.01)
        v, _ = daily_path(active, ids, 8, cfg, tape, 500)
        assert len(v) == len(ids)
        t = v[-1]
        failed = int(t[IDX["bankrupt"]])
        assert failed == (start != "2021-01-01")
        cash = t[IDX["before"]]
        qty, px = independent(
            OID, 0, int(min(cash * 0.6 / row.close, day.v.at[0] * 0.01) + 1e-10), 1
        )
        assert t[IDX["qty"]] == qty and abs(t[IDX["entry"]] - px) < 1e-10
        fee = (cfg.fee + cfg.friction) * 0.0001
        # The position is open for every minute in this range. Funding payments
        # reflect the settlement at that hour and the original short quantity.
        cash_after_open = cash - fee * qty * px
        pre_exit = cash_after_open + qty * (px - close + summed)
        net_close = pre_exit - fee * qty * close
        net_low = cash_after_open + qty * (
            px - high - fee * high + np.minimum(summed, summed - flow)
        )
        assert (net_low.min() <= 0) == failed
        assert abs(qty * summed[-1] - t[IDX["funding"]]) < 1e-7
        account_date = str((CAL[lo]).date())
        logs.append(
            dict(
                start=account_date,
                case=cost,
                date=DATE,
                symbol=row.symbol,
                oid=OID,
                before=cash,
                qty=qty,
                price=px,
                exposure=qty * px / cash,
                funding=summed[-1] * qty,
                mark_high=high.max(),
                mark_close_max=close.max(),
                print_close_max=day.c.loc[1:480].max(),
                adverse_value=net_low.min(),
                close_value=net_close.min(),
                before_exit_fee_value=pre_exit.min(),
                first_bad_high=first(net_low <= 0),
                first_bad_close=first(net_close <= 0),
                first_before_exit_fee=first(pre_exit <= 0),
                bankrupt=failed,
                after=t[IDX["after"]],
                estimated_exit_if_held=t[IDX["exit"]],
            )
        )
    a = pd.DataFrame(logs)
    save(a, OUT / "rolling_tail.csv")
    print(
        a[
            [
                "start",
                "case",
                "before",
                "qty",
                "exposure",
                "mark_high",
                "adverse_value",
                "close_value",
                "before_exit_fee_value",
                "first_bad_close",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    fetch() if p.parse_args().fetch else audit()
