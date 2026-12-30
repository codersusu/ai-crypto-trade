"""Independent clock, first 15-minute range breakout, old published ledger."""

import numpy as np
import pandas as pd
from common import OLD, T, START, MAJORS, csv, minute, ms
from sim import Market
from opportunities import within

ORIGIN = minute(START)
FIRST = ms(START)


def old_table(s, item):
    x = pd.read_csv(
        OLD / "tables" / (s.lower() + "_" + item + ".csv.gz"),
        float_precision="round_trip",
    )
    return x[x.rule == "NY_ORB"].reset_index(drop=True)


def breakouts(m, c, include_short=False):
    """Emit every crossing on the eight 15-minute bars after the first."""
    t = c.t.to_numpy()
    signals = []
    for s in MAJORS:
        x = m.bars[s]
        rng = t[:, None] + np.arange(-30, -15)
        high = x["h"][rng].max(1)
        low = x["l"][rng].min(1)
        for k in range(8):
            decision = t + 15 * k
            o = x["o"][decision - 15]
            close = x["c"][decision - 1]
            valid = (
                np.isfinite(o + close + high + low)
                & (low > 0)
                & (x["v"][decision[:, None] + np.arange(-15, 0)].sum(1) > 0)
            )
            up = (o <= high) & (close > high)
            down = (o >= low) & (close < low) & include_short
            take = valid & (up | down)
            v = c.loc[take, ["date", "xnys", "weekday"]].copy()
            v["initial"] = t[take]
            v["asset"] = s
            v["side"] = np.where(up[take], 1, -1)
            v["t"] = decision[take]
            v["ref"] = close[take]
            v["upper"] = high[take]
            v["lower"] = low[take]
            v["stop"] = np.where(up[take], low[take], high[take])
            v["clock"] = k * 15
            signals.append(v)
    return (
        pd.concat(signals, ignore_index=True)
        .sort_values(["t", "asset"])
        .reset_index(drop=True)
    )


def validate(m, signal, s):
    originals = old_table(s, "tickets")
    f = old_table(s, "fills")
    perf = old_table(s, "performance")
    whole = perf[(perf.scenario == "standard") & (perf.period == "whole")].iloc[0]
    raw = signal[(signal.asset == s) & signal.xnys & (signal.side == 1)].copy()
    raw["minute"] = raw.t - ORIGIN
    tx = originals.merge(
        raw, on=["minute", "side"], validate="one_to_one", suffixes=("_record", "")
    )
    assert len(raw) == whole.signals and len(tx) == whole.trades
    assert (tx.stop == tx.stop_record).all() and (tx.entry == tx.minute * 60 + 2).all()
    np.testing.assert_allclose(
        tx.target, tx.entry_px + 1.5 * (tx.entry_px - tx.stop), atol=2e-6, rtol=0
    )
    assert np.all(tx["exit"] <= tx.entry + 14400 + tx.exit_wait)
    v = m.bars[s]
    budget = np.minimum(tx.before * 0.25, v["q"][tx.t - 1] * 0.001)
    want = np.floor(budget / (tx.ref * 0.001)).astype(int)
    np.testing.assert_array_equal(tx.want, want)
    assert (tx.want >= tx.lots).all() and (tx.lots > 0).all()
    # Check every released execution row, including later exit attempts.
    audit = []
    equity = 1000.0
    bytrade = f.groupby("trade")
    for row in tx.itertuples():
        part = bytrade.get_group(row.order)
        e = part.iloc[0]
        cl = part.iloc[1:]
        assert e.why == 0 and e.lots == row.lots and e.second == row.entry
        assert cl.lots.abs().sum() == e.lots and len(cl) == row.parts
        assert (cl.why == row.reason).all() and cl.second.iloc[-1] == row.exit
        assert np.all(cl.second >= row.close_request)
        assert not part.second.duplicated().any()
        turnover = (part.lots.abs() * part.price * 0.001).sum()
        commission = turnover * 0.0005
        realized = (cl.lots.abs() * (cl.price - e.price) * 0.001).sum()
        fee_raw = 0.0
        fdata = m.fund[s]
        settles = 0
        for a, b, n in zip(
            part.second.iloc[:-1],
            part.second.iloc[1:],
            row.lots - np.r_[0, cl.lots.abs().cumsum().to_numpy()[:-1]],
            strict=True,
        ):
            left = FIRST + int(a) * 1000
            right = FIRST + int(b) * 1000
            # old execution clock compares integer seconds
            j, k = np.searchsorted(fdata["ms"], [left + 999, right + 999], side="right")
            fee_raw -= (
                float((fdata["price"][j:k] * fdata["rate"][j:k]).sum()) * 0.001 * n
            )
            settles += k - j
        assert settles == row.settlements
        funding = row.received - row.paid
        close = equity + realized - commission + fee_raw
        err = max(
            abs(close - row.after),
            abs(equity - row.before),
            abs(commission - row.fee),
            abs(funding - fee_raw),
            abs(row.gross - row.cost - realized),
            abs(row.turnover - turnover),
        )
        if err > 1e-5:
            raise ValueError((s, row.date, row.order, err))
        audit.append(
            dict(
                asset=s,
                date=row.date,
                t=row.t,
                order=row.order,
                entry_s=row.entry,
                last_s=row.exit,
                due=row.close_request,
                reason=row.reason,
                parts=len(cl),
                ref=row.ref,
                stop=row.stop,
                lots=row.lots,
                want=row.want,
                before=equity,
                turnover=turnover,
                commission=commission,
                funding=fee_raw,
                realized=realized,
                after=close,
                max_diff=err,
            )
        )
        equity = close
    print(
        s,
        len(raw),
        len(tx),
        len(f),
        equity,
        max(z["max_diff"] for z in audit),
        flush=True,
    )
    return audit


def eligible():
    base = pd.read_csv(T / "calendar.csv.gz")
    return base[base.weekday & within(base, "all")].copy()


def prepare():
    m = Market("archive", want_mark=False, want_spot=False)
    z = breakouts(m, eligible(), True)
    csv(z, "legacy_signals.csv.gz")
    checks = []
    for s in MAJORS:
        checks += validate(m, z, s)
    csv(checks, "legacy_audit.csv.gz")


if __name__ == "__main__":
    prepare()
