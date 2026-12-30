"""Frozen December transfer and five-date conditional audit. Known market."""

import argparse
from dataclasses import replace
import numpy as np
import pandas as pd
from common import SRC, csv
from opportunities import calendar
from venue_market import Venue, FEES, read_csv
from features import Inputs, histories, construct, M2, F, prev40
from ridge import load, fit, bounds
from baselines import raw_labels, orders
from sim import CASES, stats, run
from performance import CORE

LISTED = {
    "2026-12-01": ("BTC", 1),
    "2026-12-04": ("ETH", -1),
    "2026-12-08": ("ETH", -1),
    "2026-12-10": ("BTC", -1),
    "2026-12-18": ("ETH", 1),
}
KEY = "2026-12-04"


def charges(venue, case):
    c = CASES[case]
    return replace(c, capacity="tape", fee=FEES[venue] * (c.fee / 5))


def model(month="2026-12"):
    past, y = load("gaps")
    cutoff, ts = bounds(month)
    mask = (past.date >= cutoff) & (past.date < month + "-01") & (y.exit_ms_8 < ts)
    assert mask.sum() == 235
    a = fit("M2", past.loc[mask, M2], y.loc[mask, "net_bp_4"], names=M2)
    b = fit("F", past.loc[mask, F], y.loc[mask, "inc_bp"], names=F)
    return a, b, past[mask].tail(40), y[mask].tail(40)


def predictions(m, signal, y, inputs, history):
    a, b, last, prior = model()
    z = construct(m, inputs, history, signal, y)
    h = pd.concat([prior, y], ignore_index=True)
    for col, series in {
        "prev40": h.net_bp_4,
        "prev40clip": h.net_bp_4.clip(-500, 500),
        "prev40partial": h.net_bp_4,
        "prev40gross": 10000 * h.gross_4 / h.notional_4,
    }.items():
        z[col] = prev40(series).iloc[40:].to_numpy()
    z["prev_last_ms"] = h.exit_ms_4.ffill().shift().iloc[40:].to_numpy()
    assert (z.prev_last_ms < z.decision_ms).all()
    result = signal[["date", "asset", "side", "t", "r", "price"]].copy()
    result["dual"] = y.dual
    result["perp_flow"] = y.flow_perp
    result["spot_flow"] = y.flow_spot
    result["M2_bp"] = a.predict(z[M2])
    result["F_bp"] = b.predict(z[F])
    result["accept"] = result.M2_bp > 0
    result["F"] = result.F_bp > 0
    result["given"] = result.date.isin(LISTED.keys())
    result["oi"] = z.oi_change
    result["cb_lag"] = a.predict(z.assign(cb20=z.cb_mult_15)[M2])
    result["ignoring_oi"] = a.predict(z.assign(oi_change=np.nan)[M2])
    result["ignore_cb"] = a.predict(z.assign(cb20=np.nan)[M2])
    # This sensitivity keeps the pre-December 40 outcomes constant.
    result["static40"] = a.predict(z.assign(prev40=prior.net_bp_4.mean())[M2])
    if m.mode == "okx":
        alt = []
        for r in z.itertuples():
            q = read_csv("okx", r.asset, "oi_hourly").set_index("ms").oi
            old = q[q.index <= r.decision_ms - 900000]
            alt.append(old.iloc[-1] / old.iloc[-2] - 1 if len(old) >= 2 else np.nan)
        result["oi_1h"] = alt
        result["substitute_1h"] = a.predict(z.assign(oi_change=alt)[M2])
    for key, pair in LISTED.items():
        one = signal[signal.date == key]
        assert len(one) == 1 and (one.asset.iloc[0], one.side.iloc[0]) == pair
    return z, result


def book(m, scores):
    accounts = []
    trades = []
    actions = []
    for group in ["own", "listed"]:
        z = scores.copy()
        if group == "listed":
            z["accept"] = scores.given
        for rule in CORE:
            spec = rule
            if rule.startswith("raw_") and group == "listed":
                continue
            label = "raw" if rule.startswith("raw_") else group
            for case in CASES:
                if label == "raw" and case != "base":
                    continue
                c = charges(m.mode, case)
                plans = orders(z, spec)
                tag = dict(venue=m.mode, selection=label, rule=spec, case=case)
                x, e = run(m, plans, c, risk=True, details=True)
                info = stats(x, "dec")
                info.pop("cagr", None)
                accounts.append(dict(**tag, raw=len(z), **info))
                trades.append(x.assign(**tag))
                actions.append(e.assign(**tag))
                if case == "base":
                    for what, skip in [
                        ("without_dec04", KEY),
                        ("without_best", x.loc[x.net.idxmax(), "date"]),
                    ]:
                        rest, _ = run(
                            m, [p for p in plans if p.date != skip], c, risk=True
                        )
                        q = stats(rest, "dec")
                        q.pop("cagr", None)
                        accounts.append(
                            dict(**{**tag, "case": what}, deleted=skip, raw=len(z), **q)
                        )
    return (
        pd.DataFrame(accounts),
        pd.concat(trades, ignore_index=True),
        pd.concat(actions, ignore_index=True),
    )


def export(venue):
    m = Venue(venue)
    x = m.valid
    y = x[x.signal].reset_index(drop=True)
    lab = raw_labels(m, y, charges(venue, "base"))
    inputs = Inputs(m)
    inputs.oi = m.oi
    cal = calendar()
    history = histories(m, cal, inputs.cb)
    features, scores = predictions(m, y, lab, inputs, history)
    print(
        venue,
        scores[
            ["date", "asset", "side", "M2_bp", "accept", "given", "F_bp", "dual", "oi"]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    result, trades, events = book(m, scores)
    print(
        result.loc[
            (result["case"] == "base"),
            ["selection", "rule", "trades", "net", "mtm_dd", "extensions", "wait_out"],
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    if m.tape_quality:
        csv(m.tape_quality, venue + "_dump_vs_api.csv.gz")
    if m.retries:
        csv(
            pd.DataFrame(m.retries).drop_duplicates("url"), venue + "_retry.csv.gz", SRC
        )
    for name, q in [
        ("calendar", x),
        ("scores", scores),
        ("performance", result),
        ("trades", trades),
        ("events", events),
        ("features", features),
        ("labels", lab),
        ("warm", history[history.date >= "2026-09-01"]),
    ]:
        csv(
            q,
            "dec_"
            + venue
            + "_"
            + name
            + (".csv" if name in ["scores", "performance", "calendar"] else ".csv.gz"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("venues", nargs="*", default=["okx", "bitget", "gate"])
    for v in p.parse_args().venues:
        export(v)
