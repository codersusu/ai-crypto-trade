"""Audit exported events independently, using only the standard library."""

from collections import defaultdict
from bisect import bisect_right
from datetime import date
from functools import cache
from itertools import chain
import json
import math
from offline import ROOT, rows, check, close, stamp, MINUTE

FEES = {"binance": 5.0, "okx": 5.0, "gate": 7.5, "bitget": 6.0, "bybit": 5.5}
SRC = ROOT / "sources"
EPOCH = 1580515200000


@cache
def rates(venue, asset):
    data = (
        rows(f"fund_{asset}.csv.gz")
        if venue == "binance"
        else rows(f"{venue}_{asset}_rates.csv.gz", SRC)
    )
    z = {int(r["ms"]): r for r in data}
    return sorted(z), z


@cache
def unit(venue, asset):
    if venue == "binance":
        return 0.001, None
    if venue == "bybit":
        return (0.001 if asset == "BTC" else 0.01), 5
    d = json.loads((SRC / f"{venue}_{asset}_contract.json").read_text())
    if venue == "okx":
        return float(d["lotSz"]) * float(d["ctVal"]), 0
    if venue == "gate":
        return float(d["order_size_min"]) * float(d["quanto_multiplier"]), 0
    return float(d["sizeMultiplier"]), float(d["minTradeUSDT"])


def group(r):
    return (
        r.get("data", "-"),
        r.get("period", "dec"),
        r.get("selection", r.get("signal_source", "-")),
        r["rule"],
        r.get("case", "base"),
    )


def key(venue, r):
    return (venue, *group(r), r["date"], r["asset"], r["action"], r["time_ms"])


def fills():
    d = {}
    for p in chain(rows("participation.csv.gz"), rows("byfills_proof.csv.gz")):
        k = key(p["venue"], p)
        check(k not in d, "duplicate fill", k)
        d[k] = p
    return d


def check_prefix(proof, venue, e):
    k = key(venue, e)
    p = proof.pop(k)
    for c in ("px", "side", "qty"):
        close(e[c], p[c], k, c, tol=1e-10)
    start, t, first = map(int, (p["arrival_ms"], p["time_ms"], p["first_ms"]))
    check(start <= first <= t < start + MINUTE and start % MINUTE == 500, k, first)
    q = float(e["qty"]) * 100
    prior = float(p["prior_qty"])
    rest = q - prior
    check(0 < rest <= float(p["last_qty"]) + 1e-7 and int(p["count"]) > 0, k, rest)
    value = float(p["prior_value"]) + rest * float(p["last_price"])
    close(value / q, e["px"], k, "prefix VWAP")
    check(float(p["low"]) - 1e-6 <= value / q <= float(p["high"]) + 1e-6, k, "range")
    return (start - EPOCH - 500) // MINUTE


def ticket(r, ev, venue, proof):
    """Check all fills, retries and every settlement on remaining inventory."""
    d = r["date"]
    s = r["asset"]
    case = r.get("case", "base")
    wait = 6 if case in ("wait6", "joint") else 1
    multiplier = 2 if case in ("cost2", "joint") else 1
    u = int(r["side"])
    t = int(r["t"])
    check(
        u in (-1, 1) and int(r["decision_ms"]) == stamp(d, 10) == EPOCH + t * MINUTE,
        d,
        "clock",
    )
    first = int(r["scheduled_in"])
    last = int(r["scheduled_out"])
    ext = int(r["extend"])
    duration = (480 if ext else 241) if ext != -1 else 60 * int(r["rule"].split("_")[1])
    check(first == t + wait and last == t + duration + wait, d, case, "schedule")
    check(int(r["judge"]) == (t + 241 if ext != -1 else 0), d, "judge")
    step, minimum = unit(venue, s)
    if minimum is None:
        minimum = (
            5
            if d < "2023-11-02"
            else 20
            if s == "ETH"
            else 100
            if d < "2026-04-15"
            else 50
        )
    close(step, r["step"], d, tol=1e-12)
    close(minimum, r["minimum"], d)
    close(r["reference"], r["initial_px"], d)
    want = math.floor(float(r["before"]) * 0.60 / float(r["reference"]) / step + 1e-10)
    close(want, r["want"], d)
    if r["status"] != "filled":
        check(
            [e["action"] for e in ev] == ["no_entry", "no_capacity"]
            and float(ev[0]["volume"]) == 0
            and float(r["net"]) == 0,
            d,
            "rejected",
        )
        return
    q = float(r["qty"])
    close(q, step * int(r["lots"]), d, "lot", tol=1e-11)
    check(int(r["lots"]) <= want and float(r["notional"]) >= minimum, d, "ticket")
    entry = int(r["entry_ms"])
    end = int(r["exit_ms"])
    times, lookup = rates(venue, s)
    expected = times[bisect_right(times, entry) : bisect_right(times, end)]
    check(
        [int(e["time_ms"]) for e in ev if e["action"] == "funding"] == expected,
        d,
        "funding",
    )
    check(ev[0]["action"] == "open" and ev[-1]["action"] == "close", d, "fill order")
    check(
        int(ev[0]["time_ms"]) == entry and int(ev[-1]["time_ms"]) == end, d, "execution"
    )
    px_in = float(r["entry_px"])
    inventory = fees = slip = gross = received = paid = turnover = out = 0.0
    cursor = first
    for e in ev:
        side = int(e["side"])
        a = e["action"]
        tm = int(e["time_ms"])
        qty, px = float(e["qty"]), float(e["px"])
        if a == "funding":
            z = lookup[tm]
            check(entry < tm <= end and side == u and inventory > 0, d, a)
            close(qty, inventory, d, a, tol=1e-11)
            close(e["rate"], z["rate"], d, a, tol=1e-14)
            if venue in ("binance", "bybit"):
                close(px, z["price"], d, a)
            amount = -side * qty * px * float(e["rate"])
            received += max(0, amount)
            paid += max(0, -amount)
        elif a == "wait":
            check(
                tm == EPOCH + cursor * MINUTE and qty == 0 and inventory > 0, d, "retry"
            )
            cursor += 1
            amount = 0
        else:
            check(a in ("open", "close") and qty > 0, d, a)
            close(qty / step, round(qty / step), d, a, "integer")
            if proof is not None:
                i = check_prefix(proof, venue, e)
                check(i == cursor, d, a, "tape schedule")
            else:
                check(tm == EPOCH + cursor * MINUTE, d, a, "minute schedule")
            limit = float(e["volume"]) / 100
            planned = want * step if a == "open" else inventory
            close(
                qty,
                min(planned, math.floor((limit + 1e-10) / step) * step),
                d,
                "capacity",
                tol=1e-10,
            )
            fee = px * qty * FEES[venue] * multiplier / 10000
            impact = px * qty * 3 * multiplier / 10000
            close(e["fee"], fee, d, a, "commission", tol=1e-10)
            close(e["slip"], impact, d, a, "friction", tol=1e-10)
            fees += fee
            slip += impact
            turnover += px * qty
            amount = -fee - impact
            if a == "open":
                check(inventory == 0 and side == u, d, a)
                close(qty, q, d, a)
                close(px, px_in, d, a)
                inventory += qty
                cursor = last
            else:
                check(side == -u and inventory > 0, d, a)
                inventory -= qty
                delta = (px - px_in) * qty * u
                close(delta, e["gross"], d, a)
                amount += delta
                gross += delta
                out += px * qty
                cursor += 1
        close(amount, e["flow"], d, a, "cash")
    close(inventory, 0, d, "flat", tol=1e-10)
    net = gross - fees - slip + received - paid
    for field, x in dict(
        notional=q * px_in,
        turnover=turnover,
        gross=gross,
        commission=fees,
        friction=slip,
        received=received,
        paid=paid,
        settlement_count=len(expected),
        funding=received - paid,
        exit_px=out / q,
        net=net,
        net_bp=10000 * net / (q * px_in),
    ).items():
        close(r[field], x, d, field)


def book(name, proof):
    venue = name.removeprefix("dec_") if name.startswith("dec_") else "binance"
    if name in ("bybit", "byfills"):
        venue = "bybit"
    tape = name.startswith("dec_") or name in ("ticks", "byfills")
    accounts = defaultdict(list)
    activity = defaultdict(list)
    total = 0
    for r in rows(name + "_trades.csv.gz"):
        accounts[group(r)].append(r)
    for r in rows(name + "_events.csv.gz"):
        activity[group(r), r["date"]].append(r)
        total += 1
    summary = {"raw": "raw_runs", "model": "performance"}.get(
        name, name + "_performance"
    )
    targets = {}
    for s in rows(summary + ".csv"):
        if name == "ticks" and (
            s["lag"] != "500"
            or float(s["fee"]) != 5
            or float(s["impact"]) != 3
            or float(s["participation"]) != 0.01
        ):
            continue
        if group(s) in accounts:
            check(group(s) not in targets, name, group(s))
            targets[group(s)] = s
    for k, journal in accounts.items():
        s = targets[k]
        balance = peak = 1000.0
        dd = 0.0
        last = 0
        n = win = ext = 0
        amounts = defaultdict(float)
        peaks = defaultdict(lambda: 1000.0)
        worst = defaultdict(float)
        for r in journal:
            check(
                s["start"] <= r["date"] < s["stop"] and int(r["decision_ms"]) > last,
                k,
                "overlap",
            )
            close(r["before"], balance, k, r["date"], "previous NAV")
            ev = activity.pop((k, r["date"]))
            ticket(r, ev, venue, proof if tape else None)
            delta = float(r["net"])
            balance += delta
            close(balance, r["after"], k, r["date"], "after NAV")
            if r["status"] != "filled":
                last = int(r["decision_ms"])
                continue
            last = int(r["exit_ms"])
            n += 1
            win += delta > 0
            ext += int(r["extend"]) == 1
            peak = max(peak, balance)
            dd = max(dd, 1 - balance / peak)
            for x in ("mark", "print", "mtm", "mid"):
                worst[x] = max(
                    worst[x], float(r[x + "_dd"]), 1 - float(r[x + "_low"]) / peaks[x]
                )
                peaks[x] = max(peaks[x], float(r[x + "_high"]))
            for field in "commission friction turnover funding gross paid received settlement_count".split():
                amounts[field] += float(r[field])
        days = (date.fromisoformat(s["stop"]) - date.fromisoformat(s["start"])).days
        amounts.update(
            ending=balance,
            trades=n,
            attempts=len(journal),
            days=days,
            net=balance - 1000,
            dd=dd,
            win=win / n,
            extensions=ext,
        )
        amounts.update({x + "_dd": v for x, v in worst.items()})
        if s.get("cagr"):
            amounts["cagr"] = (balance / 1000) ** (365 / days) - 1
        for field, x in amounts.items():
            close(s[field], x, name, k, field)
    check(not activity, "orphan actions", name, len(activity))
    print(
        name,
        len(accounts),
        "paths,",
        sum(map(len, accounts.values())),
        "tickets,",
        total,
        "events",
    )
    return total


def audit():
    p = fills()
    n = len(p)
    total = sum(
        book(name, p)
        for name in (
            "raw",
            "model",
            "ticks",
            "dec_okx",
            "dec_bitget",
            "dec_gate",
            "bybit",
            "byfills",
        )
    )
    check(not p, "unmatched proof", len(p))
    print("Cashflows", total, "verified, including", n, "same-side VWAP checks")


if __name__ == "__main__":
    audit()
