"""Continuous BTC/ETH replay on Binance public best bids and asks."""

from __future__ import annotations

import argparse
from datetime import timedelta
import gc
import json

import numpy as np
import pandas as pd
from channels import all_extra
from execution import CASES, DAY, grid, replay
from ledger import verify
from market import csv, load
from post_replay import HIST, window
from quotes import V0, VEND, D0, ANCHORS, ROOT, cal, sha, stem, arrays
from public_data import T, monthdays
from research import stat
import tape
from time_base import trim_minutes, assert_clock
from touch_model import touch, pack, CONFIG
from uncertainty import logret, weights, inference

START = V0 + timedelta(days=2)
N = (VEND - START).days
assert N == 318 and len(HIST) == 29


def inputs(s, stop):
    m = load(s, stop=stop, collect_seconds=False, rebuild=False)
    k = (START - D0).days * 1440
    y = trim_minutes(grid(m), k)
    assert_clock(y)
    x = m.signals()
    x.update(all_extra(m.bars))
    books = {j: window(x[j], k) for j in HIST}
    del x, m
    gc.collect()
    n = len(y) * 60
    a = np.empty((n, 5), "i4")
    j = 0
    for tag in monthdays(START.replace(day=1), stop):
        block = tape.load(s, tag)
        skip = 0 if j else (START.day - 1) * DAY
        count = min(len(block) - skip, n - j)
        a[j : j + count] = block[skip : skip + count]
        j += count
        del block
    assert j == n
    q = np.empty_like(a)
    for i, d in enumerate(cal(START, stop)):
        p = stem("um", d, s)
        z = p.with_suffix(".zst")
        receipt = json.loads(p.with_suffix(".json").read_bytes())
        assert receipt["derived"] == sha(z) and receipt["parser"] == sha(
            ROOT / "bookscan.cpp"
        )
        assert receipt["day"] == str(d) and receipt["symbol"] == s
        raw, _ = arrays(z)
        q[i * DAY : (i + 1) * DAY] = pack(raw, d)
    print("prepared", s, len(y) // 1440, flush=True)
    return a, y, books, q


def match(r0, r, a, q):
    def group(t):
        return set(t.minute.astype(int))

    def sums(t, k):
        return (t.after - t.before)[k].sum()

    assert len(group(r)) == len(r) and len(group(r0)) == len(r0)
    z = r.entry.to_numpy("i8")
    b = a[z]
    mask = b[:, 0] == 0
    side = r.side.to_numpy()
    empty = (~mask) & (b[:, 4].astype(float) * 0.01 < b[:, 0].astype(float) * 1.0e-7)
    bonus = ~r.minute.isin(group(r0))
    lost = ~r0.minute.isin(group(r))
    assert len(r) - bonus.sum() == len(r0) - lost.sum()
    assert (bonus | ~(mask | empty)).all()
    z0 = r0.entry.to_numpy("i8")
    inds = (r0.side.to_numpy() > 0).astype("i4")
    missing = q[z0, 4] < 0
    tiny = ~missing & (q[z0, 2 + inds] < 2)
    assert (lost | ~(missing | tiny)).all()
    both0 = r0[~lost].reset_index(drop=True)
    both = r[~bonus].reset_index(drop=True)
    np.testing.assert_array_equal(both0.entry, both.entry)
    np.testing.assert_array_equal(both0.side, both.side)
    rate = (
        side * (r.entry_px.to_numpy() / (np.maximum(b[:, 0], 1) * 0.0001) - 1) * 10000
    )
    delta = sums(r, ~bonus) - sums(r0, ~lost)
    assert (
        abs(
            r.after.sub(r.before).sum()
            - r0.after.sub(r0.before).sum()
            - (delta + sums(r, bonus) - sums(r0, lost))
        )
        < 1e-6
    )
    return dict(
        tape=len(r0),
        touch=len(r),
        shared=len(both),
        added=int(bonus.sum()),
        absent=int(mask.sum()),
        size=int(empty.sum()),
        other_new=int((bonus & ~(mask | empty)).sum()),
        lost=int(lost.sum()),
        missing=int(missing.sum()),
        tiny=int(tiny.sum()),
        other_old=int((lost & ~(missing | tiny)).sum()),
        added_net=sums(r, bonus),
        lost_net=sums(r0, lost),
        same_difference=delta,
        absent_net=sums(r, mask),
        size_net=sums(r, empty),
        same_quantity=int((both0.lots == both.lots).sum()),
        same_exit=int((both0.exit == both.exit).sum()),
        arrival_bp_sum=rate[~bonus.to_numpy()].sum(),
        same_ms=int((q[z, 4] == 0).sum()),
        exit_max=r.exit_wait.max(),
        exit_over_60=int((r.exit_wait > 60).sum()),
    )


def one(s, probe):
    stop = START + timedelta(days=15) if probe else VEND
    sec, y, books, q = inputs(s, stop)
    days = (stop - START).days
    totals = []
    ledgers = []
    daily = []
    pairs = []
    for rule, book in books.items():
        anchor = None
        env = dict(symbol=s, rule=rule)
        for label in ("standard", "fee_only", *CONFIG):
            tag = dict(**env, scenario=label)
            if label in CASES and label in ("standard", "fee_only"):
                c = CASES[label]
                d, r, f = replay(book, sec, y, c, 0, days, channels=True)
                check = verify(d, r, f, c, y, sec)
                if label == "standard":
                    anchor = r.copy()
            else:
                d, r, f, check = touch(book, sec, y, q, CONFIG[label])
                if label == "touch":
                    assert anchor is not None
                    pairs.append({**env, **match(anchor, r, sec, q)})
            facts = stat(d, r)
            facts.update(start=str(START), stop=str(stop))
            totals.append({**tag, **facts})
            ledgers.append({**tag, **check})
            if label in ("standard", "fee_only", "touch", "one_more"):
                daily.append(
                    d[["nav", "stress", "entries", "open", "turnover"]]
                    .reset_index()
                    .assign(**tag)
                )
        if probe:
            break
        print("checked", s, rule, len(totals), flush=True)
    return (
        pd.DataFrame(totals),
        pd.DataFrame(ledgers),
        pd.concat(daily, ignore_index=True),
        pd.DataFrame(pairs),
    )


def bands(d):
    def paths(label):
        wide = d.loc[d.scenario == label].pivot(
            index="day", columns=["symbol", "rule"], values="nav"
        )
        assert wide.shape == (N, 58)
        return wide

    t = paths("touch")
    returns = logret(t.to_numpy())
    out = []
    for block in (30, 90):
        w = weights(N, block)
        for ref in ("cash", "standard", "fee_only"):
            if ref == "cash":
                dif = returns
            else:
                x = paths(ref)
                assert t.columns.equals(x.columns)
                dif = returns - logret(x.to_numpy())
            m = inference(dif, N, block, w)
            out.append(
                t.columns.to_frame(index=False)
                .assign(block_days=block, reference=ref)
                .join(m)
            )
    return pd.concat(out, ignore_index=True)


def run(probe=False):
    stack = []
    for s in ANCHORS:
        stack.append(one(s, probe))
        gc.collect()
        if probe:
            return
    tables = {
        k: pd.concat(rows, ignore_index=True)
        for k, rows in zip(
            ("performance", "accounting", "daily", "matching"), zip(*stack), strict=True
        )
    }
    assert len(tables["performance"]) == 58 * 12 and len(tables["matching"]) == 58
    tables["bands"] = bands(tables["daily"])
    for k, data in tables.items():
        csv(data, T / ("touch_" + k + (".csv" if k == "matching" else ".csv.gz")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", action="store_true")
    run(cli.parse_args().probe)
