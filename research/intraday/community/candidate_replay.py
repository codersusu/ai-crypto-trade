"""Short held-month mechanics for two USDC rules. Never select by this P/L."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from bars import collapse, single
from candidate_data import (
    D1,
    N,
    COIN,
    T,
    ROOT,
    sha,
    bars,
    rates,
    conversion,
    saved,
    load_proof,
)
from channels import K_PIVOT, pivot
from execution import Case, grid
from market import Market, csv
from orb_data import FIRST, BASE
from post_model import replay, Posting
from post_replay import window, MAIN
from promo_model import dated
from public_data import monthdays
from recipes import W, anchored, emit
from research import stat
import tape
import through_model

RULES = ("PIVOT_VW", "VW_TREND")
MODES = ("signed_second", "signed_ms", "posted", "active", "gross", "fees_2_5")


def history():
    prior, mids = [], []
    for tag in monthdays(BASE, D1):
        m = date.fromisoformat(tag + "-01")
        k, _ = single("m1", COIN, tag)
        prior.append(k[max(0, (FIRST - m).days) * 1440 :])
        if m < MAIN.replace(day=1):
            continue
        key = tape.stem(COIN, tag)
        f = key.with_suffix(".npz")
        stamp = json.loads(key.with_suffix(".json").read_bytes())
        assert (
            stamp["parser"] == sha(ROOT / "tapescan.cpp") and sha(f) == stamp["minute"]
        )
        with np.load(f) as z:
            mids.append(z["minute"][max(0, (MAIN - m).days) * 1440 :])
    return np.concatenate(prior), np.concatenate(mids)


def signals(x, prints):
    assert len(x) == len(prints) + W and W == (MAIN - FIRST).days * 1440
    m = prints[:, [4, 5, 10]]
    m[prints[:, 13] > 0] = np.nan
    plans = {}
    anchored(plans, x, m)
    b = collapse(x, 15)
    up, dn = pivot(b)
    plans["PIVOT_VW"] = emit(b, 15, up, dn, close_l=dn, close_s=up, kind=K_PIVOT)
    return {k: plans[k] for k in RULES}


def simulate(rule, sec, y, raw, mode):
    days, rem = divmod(len(y), 1440)
    assert days > 0 and not rem and mode in MODES and len(y) == len(raw)
    fee = np.full(len(y), 4.0)
    if mode in ("active", "gross"):
        cfg = Case() if mode == "active" else Case(0, 0)
        if mode == "gross":
            fee.fill(0.0)
        return (*dated(rule, sec, y, cfg, fee, 0, days), {}, None)
    if mode == "posted":
        return replay(rule, sec, y, Posting(0.0), fee, 0, days, 100)
    if mode == "fees_2_5":
        z = through_model.flow_for(raw, rule)
        proof = through_model.conditions(z, "signed_second")
        fee.fill(5.0)
        return through_model.specialized()(
            rule, sec, y, Posting(2.0), fee, 0, days, 100, proof
        )
    return through_model.run(rule, sec, y, fee, 0, days, raw, mode)


def main():
    first, last = conversion()
    kilo, sec = saved()
    left, mom = history()
    x = np.vstack((left, bars("m1")))
    books = signals(x, np.vstack((mom, kilo)))
    cut = (D1 - MAIN).days * 1440
    assert len(x) == W + cut + N * 1440 and len(mom) == cut
    # Only the preceding minute, current marks and current settlements go to the
    # ledger. Re-start at 1,000 USDC. Do not feed pre-December exposure forward.
    m = Market(COIN, x[cut:], bars("mark1"), rates(), None, None, None, sec, None)
    y = grid(m)
    y[:, 2] = 20.0
    raw = load_proof()
    results = []
    audit = []
    paths = []
    tickets = []
    fills = []
    for name in RULES:
        b = window(books[name], cut)
        for mode in MODES:
            d, r, f, check, summary, _ = simulate(b, sec, y, raw, mode)
            tag = dict(symbol=COIN, rule=name, scenario=mode)
            facts = stat(d, r)
            assert np.isnan(facts["cagr"])
            facts.update(start=str(D1), stop=str(tape.HOLD_STOP))
            high = (r.after - r.before).max() if len(r) else 0
            facts.update(
                best_trade=high,
                without_best=facts["final"] - 1000 - high,
                fx_open=first,
                fx_close=last,
                converted=facts["final"] * last / first,
                converted_11=facts["final"]
                * last
                / first
                * (1 - 0.0011)
                / (1 + 0.0011),
            )
            records = {**tag, **facts, **summary}
            results.append(records)
            audit.append({**tag, **check})
            paths.append(
                d[["nav", "stress", "entries", "fee", "open"]]
                .reset_index()
                .assign(**tag)
            )
            tickets.append(r.assign(order=np.arange(len(r)), **tag))
            fills.append(f.assign(**tag))
            print(name, mode, len(r), round(facts["final"], 4), flush=True)
    for k, obj in (
        ("performance", pd.DataFrame(results)),
        ("accounting", pd.DataFrame(audit)),
        ("daily", pd.concat(paths)),
        ("tickets", pd.concat(tickets)),
        ("fills", pd.concat(fills)),
    ):
        csv(obj, T / f"candidate_{k}.csv.gz")


if __name__ == "__main__":
    main()
