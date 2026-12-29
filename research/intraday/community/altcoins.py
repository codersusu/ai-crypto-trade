"""Migration of entry direction, not exit orders, to the point-in-time altcoin panel.

Rows belong to listing identities. The day/rank is selected at the decision
clock, not at the start of the trigger candle. An announcement can only
remove an order. No later price, volume or listing status selects a trade.
"""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import time
import numpy as np
import pandas as pd

from channels import DATES, emp, cloud, triple, pivot
from recipes import SOURCE_DATES, crossed
from bars import ema
from quotes import CACHE, D0
from market import csv
from public_data import T
from legacy import Account, Scenario, measure, reconstruct, new_floors
from panel import CAL, OPEN, Q, V, C, ACTIVE, LOW, HIGH
from notices import eligible

HOLD = {
    "SPIKE": 60,
    "MACD15": 60,
    "TRIPLE": 60,
    "PIVOT_VW": 60,
    "EMP_HA": 240,
    "ICHIMOKU": 240,
}
# Number of contiguous, valid input intervals each rule requires.
WARM = {
    "SPIKE": 22,
    "MACD15": 200,
    "TRIPLE": 200,
    "PIVOT_VW": 96,
    "EMP_HA": 25,
    "ICHIMOKU": 179,
}
ORIGIN = SOURCE_DATES | DATES
START = CAL.get_loc("2024-01-01")
LATE = CAL.get_loc("2025-01-01")
SCENARIOS = {
    "standard": Scenario(delay=1, bps=8, vwap_only=True),
    "gross": Scenario(delay=1, bps=0, vwap_only=True),
    "fee_only": Scenario(delay=1, bps=5, vwap_only=True),
    "low_fee": Scenario(delay=1, bps=4.5, vwap_only=True),
    "plus_one": Scenario(delay=1, bps=6, vwap_only=True),
    "stress": Scenario(delay=1, bps=12, vwap_only=True),
    "prior": Scenario(delay=2, bps=12),
    "skip_disputed": Scenario(delay=1, bps=8, vwap_only=True, blackout=True),
    "thin": Scenario(delay=1, bps=8, vwap_only=True, participation=0.0001),
    "pay_only": Scenario(delay=1, bps=8, vwap_only=True, funding=2),
}
BASE = CACHE / "altcoins"


def segments(z):
    breaks = (np.diff(z.id) != 0) | (np.diff(z.day) != 1)
    starts = np.r_[0, np.flatnonzero(breaks) + 1, len(z)]
    for start, stop in zip(starts[:-1], starts[1:]):
        if z.pair.iloc[start] not in ("BTCUSDT", "ETHUSDT"):
            yield int(start), int(stop)


def build_bars(a, i, j, n):
    five = a.five[i:j].reshape(-1, n // 5, 8)
    o = a.tape[i:j, ::n, OPEN].ravel()
    values = dict(
        open=o,
        high=five[:, :, HIGH].max(1),
        low=five[:, :, LOW].min(1),
        close=five[:, -1, C],
        volume=five[:, :, V].sum(1),
    )
    b = pd.DataFrame(values)
    good = (
        (five[:, :, ACTIVE] > 0).all(1)
        & np.isfinite(five[:, :, Q]).all(1)
        & np.isfinite(b).all(axis=1).to_numpy()
    )
    good &= (
        (b.low > 0)
        & (b.high >= b.open)
        & (b.low <= b.open)
        & (b.high >= b.close)
        & (b.low <= b.close)
        & (b.volume > 0)
    )
    b.loc[~good, :] = np.nan
    return b


def entries(q, h):
    def lag(s):
        return s.shift(2).rolling(20)

    lo = lag(q.low).min()
    hi = lag(q.high).max()
    vol = q.volume.shift() > 3 * lag(q.volume).median()
    up = (
        vol
        & (q.low.shift() < lo)
        & (q.low >= q.low.shift())
        & (q.close > lo)
        & (q.close > q.open)
    )
    dn = (
        vol
        & (q.high.shift() > hi)
        & (q.high <= q.high.shift())
        & (q.close < hi)
        & (q.close < q.open)
    )
    rules = {"SPIKE": (up, dn)}
    macd = ema(q.close, 12) - ema(q.close, 26)
    fast = ema(macd, 9)
    slow = ema(q.close, 200)
    rules["MACD15"] = (
        crossed(macd, fast) & (q.close > slow) & (macd < 0),
        crossed(macd, fast, False) & (q.close < slow) & (macd > 0),
    )
    rules["TRIPLE"] = triple(q)[:2]
    rules["PIVOT_VW"] = pivot(q)
    rules["EMP_HA"] = (emp(h)[0], False)
    rules["ICHIMOKU"] = (cloud(h)[0], False)
    out = {}
    for rule, (buy, sell) in rules.items():
        b = h if HOLD[rule] == 240 else q
        warmed = b.close.notna().rolling(WARM[rule]).sum() == WARM[rule]
        direction = np.where(warmed & buy, 1, np.where(warmed & sell, -1, 0)).astype(
            "i1"
        )
        out[rule] = direction
    return out


def signals(a, limit=None):
    z = a.z
    raw = {rule: np.zeros((len(CAL) * 96, 36), "i1") for rule in HOLD}
    audit = []
    elapsed = time.monotonic()
    rk = z["rank"].to_numpy()
    ds = z.day.to_numpy()
    for seq, (i, j) in enumerate(segments(z)):
        if limit and seq >= limit:
            break
        q, h = build_bars(a, i, j, 15), build_bars(a, i, j, 60)
        s = entries(q, h)
        if seq % 40 == 0 and j - i >= 4:
            early = entries(q.iloc[:-96], h.iloc[:-24])
            for rule in HOLD:
                np.testing.assert_array_equal(
                    s[rule][: len(early[rule])], early[rule], err_msg=rule
                )
        tag = dict(
            symbol=z.symbol.iloc[i],
            id=int(z.id.iloc[i]),
            begin=str(z.date.iloc[i].date()),
            end=str(z.date.iloc[j - 1].date()),
            days=j - i,
            ranked=int((rk[i:j] > 0).sum()),
            gap15=int(q.close.isna().sum()),
            gap60=int(h.close.isna().sum()),
        )
        for rule, directions in s.items():
            factor = 4 if HOLD[rule] == 240 else 1
            ix = np.flatnonzero(directions)
            local = (ix + 1) * factor
            # Including a last completed candle makes a signal belong to
            # the next day's identity and rank if (and only if) it is active.
            keep = local < (j - i) * 96
            ix = ix[keep]
            local = local[keep]
            row = i + local // 96
            where = ds[row] * 96 + local % 96
            col = rk[row] - 1
            keep = (col >= 0) & (where >= 0) & (where < len(CAL) * 96)
            pos = where[keep]
            k = col[keep]
            assert np.all(a.ranks[pos // 96, k] == row[keep])
            assert not raw[rule][pos, k].any()
            raw[rule][pos, k] = directions[ix[keep]]
            tag[rule] = int(keep.sum())
        audit.append(tag)
        if (seq + 1) % 100 == 0:
            print("segments", seq + 1, round(time.monotonic() - elapsed, 1), flush=True)
    stats = []
    output = {}
    for rule, s in raw.items():
        vetted = np.ascontiguousarray(eligible(s, HOLD[rule]))
        output[rule] = vetted
        stats.append(
            dict(
                rule=rule,
                warm=WARM[rule],
                hold=HOLD[rule],
                signals=np.count_nonzero(s),
                excluded=np.count_nonzero(vetted != s),
                active=np.count_nonzero(vetted),
                long=(vetted > 0).sum(),
                short=(vetted < 0).sum(),
                digest=hashlib.sha256(vetted).hexdigest(),
            )
        )
    return output, pd.DataFrame(audit), pd.DataFrame(stats)


def periods(rule):
    after = (date.fromisoformat(ORIGIN[rule]) - D0).days + 1
    return dict(
        whole=(0, len(CAL)),
        early=(0, START),
        validation=(START, LATE),
        late=(LATE, len(CAL)),
        published=(max(0, after), len(CAL)),
    )


def evaluate(a, signals, testing):
    a.rules[:, 1] = new_floors(a.z)
    rows = []
    checks = []
    ledgers = []
    daily = []
    for rule, s in signals.items():
        for period, (start, end) in periods(rule).items():
            if testing and period != "whole":
                continue
            for name, case in SCENARIOS.items():
                trace = name == "standard"
                if testing and not trace:
                    continue
                key = dict(rule=rule, period=period, scenario=name)
                d, log = a.run(s, HOLD[rule], start, end, case, log=trace)
                r = measure(d)
                if len(d) < 365:
                    r["cagr"] = np.nan
                if trace:
                    fills, check = reconstruct(
                        a, s, HOLD[rule], start, end, case, d, log
                    )
                    checks.append({**key, **check})
                    daily.append(
                        d[["nav", "stress_dd", "opened", "turnover"]]
                        .rename(columns={"stress_dd": "stress", "opened": "entries"})
                        .assign(day=np.arange(start, end), **key)
                    )
                    if len(fills):
                        by_coin = fills.groupby("symbol", sort=False).net.sum()
                        r.update(
                            instruments=len(by_coin),
                            positive_coins=(by_coin > 0).sum(),
                            top_symbol=by_coin.idxmax(),
                            top_symbol_net=by_coin.max(),
                            ex_best5=fills.net.sum() - fills.net.nlargest(5).sum(),
                            ex_top_coin=fills.net.sum() - by_coin.max(),
                            profitability=(fills.net > 0).mean(),
                            median_bp=fills.net_bp.median(),
                            worst_bp=fills.net_bp.min(),
                        )
                        if period in ("whole", "late"):
                            ledgers.append(fills.assign(**key))
                rows.append({**key, **r})
        print("checked", rule, len(rows), flush=True)
    if testing:
        return
    for label, table in (
        ("performance", pd.DataFrame(rows)),
        ("accounting", pd.DataFrame(checks)),
        ("tickets", pd.concat(ledgers, ignore_index=True)),
        ("daily", pd.concat(daily, ignore_index=True)),
    ):
        csv(table, T / ("alts_" + label + ".csv.gz"))


def run(mode, probe):
    BASE.mkdir(parents=True, exist_ok=True)
    a = Account()
    if mode == "generate":
        frames, meta, summary = signals(a, probe)
        if probe:
            print(len(meta), summary.active.to_list(), flush=True)
            return
        assert meta.ranked.sum() == len(CAL) * 34
        csv(meta, T / "alts_panel.csv.gz")
        csv(summary, T / "alts_signals.csv")
        for rule, s in frames.items():
            np.save(BASE / (rule + ".npy"), s)
    elif mode == "replay":
        summary = pd.read_csv(T / "alts_signals.csv").set_index("rule")
        frames = {r: np.load(BASE / (r + ".npy")) for r in HOLD}
        for rule, f in frames.items():
            assert hashlib.sha256(f).hexdigest() == summary.loc[rule, "digest"]
        evaluate(a, frames, bool(probe))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["generate", "replay"])
    p.add_argument("--probe", type=int)
    args = p.parse_args()
    run(args.task, args.probe)
