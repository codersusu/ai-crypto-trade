"""Flat 4 bp sensitivity on Binance USDT. Not a reconstructed fee calendar."""

from datetime import date
import argparse
import gc
import numpy as np
import pandas as pd

from channel_replay import periods
from channels import DATES, SLOW, all_extra
from execution import grid, Case, replay
from ledger import verify
from market import load, csv
from public_data import D1, ANCHORS, T
from research import intervals, stat, RULES


def run(symbol, test=False):
    m = load(
        symbol, date(2021, 6, 1) if test else D1, collect_seconds=True, rebuild=False
    )
    y = grid(m)
    recipes = m.signals()
    supplementary = all_extra(m.bars)
    rows = []
    for group, names in [("primary", RULES), ("extra", DATES | SLOW)]:
        more = group == "extra"
        if not test:
            pre = symbol[:3].lower() + ("_extra_" if more else "_")
            ref = pd.read_csv(T / f"{pre}performance.csv.gz")
            ref = ref[ref.scenario.eq("standard")].set_index(
                ["rule", "period"], verify_integrity=True
            )
        for k in names:
            signals = (supplementary if more else recipes)[k]
            for label, (a, b) in (periods if more else intervals)(k, m.days).items():
                if test and label != "whole":
                    continue
                pair = {}
                for fee in (5, 4):
                    case = Case(fee, 1)
                    d, t, f = replay(
                        signals,
                        m.seconds,
                        y,
                        case,
                        a,
                        b,
                        hold=k == "HOLD",
                        channels=more,
                    )
                    verify(d, t, f, case, y, m.seconds)
                    x = stat(d, t)
                    x["max_30d"] = d.turnover.rolling(30, min_periods=1).sum().max()
                    np.testing.assert_allclose(
                        x["fee"], x["turnover"] * fee / 10000, atol=1.0e-7, rtol=1.0e-10
                    )
                    if fee == 5 and not test:
                        r = ref.loc[k, label]
                        for col in [
                            "final",
                            "trades",
                            "turnover",
                            "fee",
                            "price",
                            "stress",
                            "paid",
                            "received",
                        ]:
                            np.testing.assert_allclose(
                                x[col], r[col], atol=1.0e-7, rtol=1.0e-10
                            )
                    pair[fee] = x
                rows.append(
                    dict(
                        symbol=symbol,
                        group=group,
                        rule=k,
                        period=label,
                        **pair[4],
                        ref_final=pair[5]["final"],
                        ref_fee=pair[5]["fee"],
                        ref_max_30d=pair[5]["max_30d"],
                        gain=pair[4]["final"] - pair[5]["final"],
                    )
                )
            print(symbol, k, len(rows), flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    frames = []
    for symbol in ANCHORS:
        frames.append(run(symbol, args.probe))
        gc.collect()
        if args.probe:
            break
    if not args.probe:
        out = pd.concat(frames, ignore_index=True)
        assert not out.duplicated(["symbol", "rule", "period"]).any()
        csv(out, T / "old_usdt.csv.gz")
