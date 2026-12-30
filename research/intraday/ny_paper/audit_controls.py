"""Cross-check the paper pricing and accounting on prior archived trade windows.

Optional offline dependency: NumPy from research/intraday/ny_pool. Historical
quotes and directional prints are already reduced to the fields formerly used
by the two estimators. This is a parity test, not a reconstruction of live BOOK.
"""

from __future__ import annotations

import csv
import gzip
from contextlib import ExitStack
from datetime import date

import numpy as np

from foundation import ROOT, F, M, require, target
from execution import controls, requested
from ledger import account

SRC = ROOT.parent / "ny_pool" / "sources"
OUT = SRC.parent / "tables"


def rows(place, name):
    with gzip.open(place / (name + ".csv.gz"), "rt") as f:
        yield from csv.DictReader(f)


def market(name):
    with np.load(SRC / (name + ".npz"), allow_pickle=False) as data:
        return (
            {int(v): i for i, v in enumerate(data["oid"])},
            data["quotes"],
            data["offsets"],
            data["hour_ptr"],
            data["fund"],
        )


def bar(t, q, side):
    # Input already contains only the relevant side on a directional retry.
    # Convert price/quantity to the (quote,base) fields consumed by controls.
    _, p, v = map(float, q)
    total = p * v if v else 0.0
    return [
        t,
        None,
        None,
        None,
        None,
        v,
        t + M - 1,
        total,
        None,
        v if side == 1 else 0.0,
        total if side == 1 else 0.0,
    ]


def tape(store, oid, h, t, u):
    """Only time, size, price and direction are required. No fabricated trade IDs."""
    key = f"{oid}_h{h}"
    chunks = [z[key] for z in store if key in z]
    require(bool(chunks), "no historical window")
    return [
        [t + int(delta), None, float(price), float(size), u]
        for a in chunks
        for delta, price, size in a
    ]


def archived(log, model, sample, total, directional, core_exit, feeds, before):
    oid = int(log["oid"])
    row = sample[oid]
    d = date.fromisoformat(row["date"])
    s = row["symbol"].split("@")[0] + "USDT"
    u = 1 if float(row["ret"]) > 0 else -1
    ref = float(row["close"])
    step = float(row["step"])
    old_floor = 100 if s == "BTCUSDT" and "2023-11-02" <= str(d) < "2026-04-15" else 5
    info = dict(symbol=s, step=step, minimum=step, maximum=1e15, floor=old_floor)
    intent = requested(info, ref, before)
    ticket = dict(symbol=s, side=u, close=ref, info=info)
    signed = model == "FLOW"
    core = signed and oid in core_exit
    source = directional if signed and not core else total
    mapping, quotes, ptr, hours, all_funds = source
    i = mapping[oid]
    origin = int(target(d))
    planned = int(target(d, True))
    funds = []
    for j, f in enumerate(all_funds[hours[i] : hours[i + 1]]):
        if j > 0 and f[5] > 0:
            funds.append(
                dict(
                    time=origin - M + j * 60 * M + int(f[1]),
                    rate=float(f[0]),
                    mark=float(f[2]),
                )
            )
    legs = []
    for h, t0, opening, side in [(0, origin, True, u), (8, planned, False, -u)]:
        if not intent:
            break
        pos = i + (0 if opening else 3 * len(mapping))
        q = quotes[ptr[pos] : ptr[pos + 1]]
        if core and not opening:
            q = np.vstack(
                (q[0], np.column_stack((np.zeros(len(core_exit[oid])), core_exit[oid])))
            )
        for j in range(1, len(q)):
            t = t0 + (j - 1) * M
            obs = dict(
                start=t,
                finalized=t + M,
                bars=[bar(t - M, q[j - 1], side), bar(t, q[j], side)],
            )
            if signed and j == 1:
                obs["trades"] = tape(feeds, oid, h, t, side)
            x = controls(model, info, ref, intent, side, opening, obs, j == 1)
            legs.append(dict(t=t, opening=opening, orders={model: x}))
            if opening:
                intent = x["lots"]
                break
            intent -= x["lots"]
            if not intent:
                break
    acc = account(model, before, ticket, legs, funds)
    require(not acc["left"], f"missing exit {d} {s}")
    return acc, legs


def run():
    sample = {int(r["oid"]): r for r in rows(SRC, "opens")}
    total = market("market")
    signed = market("direction_market")
    with np.load(SRC / "core_exit.npz", allow_pickle=False) as blob:
        closing = {int(k): a[2] for k, a in zip(blob["oid"], blob["sides"])}
    with ExitStack() as stack:

        def load(name):
            return stack.enter_context(
                np.load(SRC / (name + "_slices.npz"), allow_pickle=False)
            )

        mainstream = [load("core"), load("extended")]
        other = [load("expanded")]
        for m, name in [("MINUTE", "add_ledger"), ("FLOW", "paired_detail")]:
            max_error = 0.0
            count = late = 0
            before = F["start_usdt"]
            for log in rows(OUT, name):
                if log["rule"] != "U_KEEP_range" or log["hours"] != "8":
                    continue
                oid = int(log["oid"])
                a, legs = archived(
                    log,
                    m,
                    sample,
                    total,
                    signed,
                    closing,
                    mainstream if oid in closing else other,
                    before,
                )
                if m == "FLOW":
                    require(
                        abs(a["entry_qty"] - float(log["qty"])) < 1e-6
                        and abs(a["funding"] - float(log["funding"])) < 1e-6,
                        "fill or funding " + log["date"],
                    )
                count += 1
                late += len(legs) > 2
                diff = abs(a["cash"] - float(log["after"]))
                require(
                    diff < 1e-6,
                    f"balance {m} {log['date']} {a['cash']} {log['after']} {diff}",
                )
                max_error = max(max_error, diff)
                before = a["cash"]
            require(count == 1509, "historical count")
            require(late == {"MINUTE": 815, "FLOW": 638}[m], "exit delays mismatch")
            print(
                m,
                count,
                "signals",
                late,
                "delayed exits",
                before,
                "ending",
                max_error,
                "max balance error",
            )


def later():
    """December had a separate 1,000 USDT start. Only the aggregate flow has a full daily reference ledger."""
    sample = {int(r["oid"]): r for r in rows(SRC, "later_opens")}
    total = market("later")
    direction = market("later_direction")
    logs = [
        r
        for r in rows(OUT, "short_core_ledger")
        if r["rule"] == "U_KEEP_range"
        and r["hours"] == "8"
        and r["lag"] == "500"
        and r["mode"] == "direction"
        and r["case"] == "base"
    ]
    require(len(logs) == 19, "December sample size")
    with (OUT / "add_later.csv").open() as f:
        (reference,) = [
            float(r["ending"])
            for r in csv.DictReader(f)
            if r["rule"] == "U_KEEP_range" and r["hours"] == "8" and r["case"] == "base"
        ]
    with ExitStack() as stack:
        windows = [
            stack.enter_context(np.load(SRC / (n + "_slices.npz"), allow_pickle=False))
            for n in ("short_tape", "short_core")
        ]
        for m in ("MINUTE", "FLOW"):
            cash = F["start_usdt"]
            for log in logs:
                a, _ = archived(log, m, sample, total, direction, {}, windows, cash)
                cash = a["cash"]
                if m == "FLOW":
                    require(
                        abs(cash - float(log["after"])) < 1e-6, "December flow replay"
                    )
            if m == "MINUTE":
                require(abs(cash - reference) < 1e-6, "December minute replay")
            print("December", m, len(logs), "signals", cash, "ending")


if __name__ == "__main__":
    run()
    later()
