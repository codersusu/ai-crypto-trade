"""Offline reconciliation of public community results with the Python standard library.

No exchange, account credentials, build tool, cache, or research modules are used.
Checks validate accounting, coverage and published bytes, not market assumptions.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import gzip
import hashlib
from itertools import groupby
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SEAL = ROOT / "checksums.sha256"
COUNT = Counter()
STAGE = False


def require(ok, where):
    if not ok:
        raise ValueError(f"reconciliation failed at {where}")


def near(a, b, where, tol=4e-6):
    require(math.isclose(float(a), float(b), rel_tol=3e-10, abs_tol=tol), (where, a, b))


def published():
    paths = [
        p
        for p in ROOT.iterdir()
        if p.is_file()
        and p != SEAL
        and p.suffix
        in (".md", ".py", ".cpp", ".inc", ".html", ".txt", ".svg", ".in", ".js", ".css")
    ]
    for name in ("sources", "tables"):
        paths.extend(p for p in (ROOT / name).rglob("*") if p.is_file())
    for p in sorted(paths):
        require(not p.is_symlink() and p.resolve().is_relative_to(ROOT), p)
        yield p


def hashes(write=False):
    lines = []
    for p in published():
        with p.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        lines.append(digest + "  " + p.relative_to(ROOT).as_posix() + "\n")
    data = "".join(lines)
    if write:
        SEAL.write_text(data, encoding="utf-8")
    else:
        expected = SEAL.read_text(encoding="utf-8")
        if data != expected:
            delta = set(data.splitlines()) ^ set(expected.splitlines())
            raise ValueError(f"missing, changed or extra files: {sorted(delta)[:8]}")
    COUNT["files"] = len(lines)


def path(label, sub="tables"):
    a = ROOT / sub / (label + ".csv")
    b = a.with_suffix(".csv.gz")
    require(not (a.is_file() and b.is_file()), label)
    return b if b.is_file() else a


def include(label):
    if path(label).is_file():
        return True
    require(STAGE, label)
    return False


def rows(label, sub="tables"):
    p = path(label, sub)
    with (gzip.open if p.suffix == ".gz" else open)(
        p, "rt", encoding="utf-8", newline=""
    ) as stream:
        r = csv.DictReader(stream)
        require(r.fieldnames and len(set(r.fieldnames)) == len(r.fieldnames), p.name)
        for i, row in enumerate(r, 2):
            require(None not in row and None not in row.values(), (p.name, i))
            yield row


def val(r, key):
    x = float(r[key])
    require(math.isfinite(x), key)
    return x


def num(r, key):
    x = val(r, key)
    require(x.is_integer(), key)
    return int(x)


def total(r, names):
    return math.fsum(val(r, k) for k in names.split())


def key(r, cols):
    return tuple(r[k] for k in cols.split())


def unique(label, cols):
    data = {}
    for r in rows(label):
        k = key(r, cols)
        require(k not in data, (label, k))
        data[k] = r
    return data


def pnl(r, check_clock=True):
    end = val(r, "final")
    n = num(r, "days")
    if check_clock:
        require(
            (date.fromisoformat(r["stop"]) - date.fromisoformat(r["start"])).days == n,
            r.get("rule"),
        )
    require(
        n > 0 and end > 0 and val(r, "turnover") >= 0 and val(r, "fee") >= 0,
        r.get("rule"),
    )
    near(
        end,
        1000 + total(r, "price received") - total(r, "fee execution paid"),
        "cash",
        8e-6,
    )
    near(end / 1000 - 1, val(r, "total"), "return")
    if r.get("cagr"):
        near((end / 1000) ** (365 / n) - 1, val(r, "cagr"), "annual")
    if "outside_top5" in r:
        near(end - 1000, total(r, "outside_top5 top5"), "exclude five")
    if r.get("all_in_budget_bp"):
        near(
            (val(r, "price") + val(r, "received") - val(r, "paid"))
            * 1e4
            / val(r, "turnover"),
            val(r, "all_in_budget_bp"),
            "budget",
        )
    if "attempts" in r:
        near(num(r, "signals"), total(r, "attempts overlap"), "signal count")
        near(
            num(r, "attempts"),
            total(r, "trades stale too_small no_tape no_capacity"),
            "attempt count",
        )
    if "out_stop" in r:
        near(
            num(r, "trades"),
            total(r, "out_time out_indicator out_stop out_target out_end out_gap"),
            "exits",
        )
    COUNT["paths"] += 1


def daily(label, data, cols, default=None, only=None):
    """Daily wealth, trades, drawdowns and stress from the released paths."""
    seen = set()

    def ident(r):
        return key(r, cols) + (r.get("scenario", default),)

    for k, stream in groupby(rows(label), key=ident):
        require(k in data and k not in seen, (label, k))
        seen.add(k)
        ref = data[k]
        p = 1000.0
        peak = 1000.0
        draw = stress = 0.0
        orders = n = 0
        start = None
        for r in stream:
            i = num(r, "step" if "step" in r else "day")
            if start is None:
                start = i
            require(i == start + n, (label, k, i))
            p = val(r, "nav")
            require(p > 0, k)
            peak = max(peak, p)
            draw = max(draw, 1 - p / peak)
            stress = max(stress, val(r, "stress"))
            orders += num(r, "entries")
            n += 1
        if "days" in ref:
            near(n, ref["days"], k)
        near(orders, ref.get("trades", ref.get("entries")), k)
        near(p, ref["final"], k)
        near(draw, ref["drawdown"], k)
        near(stress, ref.get("stress", ref.get("stress_dd")), k)
        COUNT["days"] += n
    if only:
        expected = {k for k, r in data.items() if only(r)}
        require(seen == expected, (label, sorted(seen ^ expected)[:3]))


def account(label, cols, default="standard", only=None, count=None):
    """Check all fee scenarios, including explicitly unclosed paths."""
    data = unique(label + "_performance", cols + " scenario")
    if count is not None:
        require(len(data) == count, (label, len(data)))
    audit = unique(label + "_accounting", cols + " scenario")
    require(audit.keys() == data.keys(), label)
    for k, r in data.items():
        a = audit[k]
        status = r.get("status", "closed")
        require(status == a.get("status", "closed"), k)
        if status != "closed":
            require(status == "unclosed" and not r["final"], k)
            COUNT["unclosed"] += 1
            continue
        pnl(r)
        require(
            num(a, "trades") == num(r, "trades")
            and num(a, "fills") >= 2 * num(a, "trades"),
            k,
        )
        near(a["settlements"], r["funding_n"], k)
        for f in "price inventory nav cash trade funding".split():
            near(a[f + "_error"], 0, (k, f), 1e-6)
        require(re.fullmatch(r"[a-f0-9]{64}", a["movement_hash"]), k)
    if only is None:

        def only(r):
            return r["scenario"] == default and r.get("status", "closed") == "closed"

    daily(label + "_daily", data, cols, default, only)
    return data


def positions(label, performance, cols, period):
    """Cash from signed contracts, checked against each saved order and ticket.

    One independently simulated round trip per ticket. All partial exits
    count, including a final exit after the desired close second.
    """
    fills = rows(label + "_fills")
    previous = {}
    for k, items in groupby(rows(label + "_tickets"), key=lambda r: key(r, cols)):
        require(k not in previous, (label, k))
        cash = 1000.0
        last = -1
        fees = turn = paid = received = 0.0
        n = 0
        for t in items:
            require(num(t, "order") == n and num(t, "side") in (-1, 1), (label, k, n))
            near(cash, t["before"], k)
            side = num(t, "side")
            size = num(t, "lots")
            require(0 < size <= num(t, "want") and last < num(t, "entry"), k)
            near(num(t, "exit") - num(t, "close_request"), t["exit_wait"], k)
            pos = 0
            flow = turnover = out_amount = 0.0
            for j in range(1 + num(t, "parts")):
                leg = next(fills)
                require(key(leg, cols) == k and num(leg, "trade") == n, (label, n, j))
                ts = num(leg, "second")
                delta = num(leg, "lots")
                px = val(leg, "price")
                require(
                    px > 0 and ts > last and num(leg, "request") <= ts, (k, ts, last)
                )
                last = ts
                if j == 0:
                    require(
                        delta == size * side
                        and num(leg, "why") == 0
                        and ts == num(t, "entry"),
                        k,
                    )
                    near(px, t["entry_px"], k)
                else:
                    require(
                        num(leg, "why") != 0
                        and pos * delta < 0
                        and abs(delta) <= abs(pos),
                        k,
                    )
                    out_amount += abs(delta) * px
                pos += delta
                flow -= delta * 0.001 * px
                turnover += abs(delta) * 0.001 * px
                COUNT["fills"] += 1
            require(pos == 0 and last == num(t, "exit"), k)
            near(out_amount / size, t["exit_px"], k, 2e-6)
            near(turnover, t["turnover"], k)
            near(flow, val(t, "gross") - val(t, "cost"), k)
            cash = (
                val(t, "before")
                + flow
                - val(t, "fee")
                - val(t, "paid")
                + val(t, "received")
            )
            near(cash, t["after"], (label, k, n))
            turn += turnover
            fees += val(t, "fee")
            paid += val(t, "paid")
            received += val(t, "received")
            n += 1
        previous[k] = n
        COUNT["tickets"] += n
        match = performance[k + (period, "standard")]
        for x, f in (
            (n, "trades"),
            (turn, "turnover"),
            (fees, "fee"),
            (paid, "paid"),
            (received, "received"),
            (cash, "final"),
        ):
            near(x, match[f], (k, f), 8e-6)
    require(next(fills, None) is None, label)
    expected = {
        k[:-2]
        for k, r in performance.items()
        if k[-2:] == (period, "standard")
        and r.get("status", "closed") == "closed"
        and num(r, "trades")
    }
    require(expected == set(previous), label)


def signed_assets(r):
    near(
        r["final"],
        1000 + total(r, "price receipts") - total(r, "payments friction penalty"),
        "multi",
        2e-5,
    )
    COUNT["paths"] += 1


def old_paths():
    def index(r):
        return (r["rule"], r["period"], r["reference"], val(r, "bps"))

    old = {index(r): r for r in rows("price_checks", "../tables")}
    data = unique("legacy", "rule period floor delay reference bps")
    matches = 0
    for r in data.values():
        signed_assets(r)
        if (
            r["floor"] == "original"
            and num(r, "delay") == 2
            and val(r, "bps") in (0, 5, 12)
        ):
            other = old[index(r)]
            for k in "final entries drawdown turnover price friction shortfall receipts payments one_min".split():
                near(r[k], other[k], ("frozen", index(r), k), 8e-6)
            matches += 1
    require(len(data) == 4536 and matches == 378, "legacy")
    audit = unique("legacy_check", "rule period floor delay reference bps")
    require(len(audit) == 84 and audit.keys() <= data.keys(), "legacy ledger")
    for a in audit.values():
        near(a["nav_diff"], 0, "legacy")
        near(a["stress_diff"], 0, "legacy")
    COUNT["frozen"] = matches


def multiple(label):
    alts = label in ("alts", "open_peers")
    tags = "rule period" if alts else "asset source rule hold period"
    data = unique(label + "_performance", tags + " scenario")
    require(len(data) == (300 if alts else 120), label)
    for r in data.values():
        if alts:
            signed_assets(r)
        else:
            near(val(r, "final") / 1000 - 1, val(r, "total"), label)
            COUNT["paths"] += 1
    audit = unique(label + "_accounting", tags + " scenario")
    require(audit.keys() == {k for k in data if k[-1] == "standard"}, label)
    for r in audit.values():
        near(r["nav_diff"], 0, label)
        near(r["stress_diff"], 0, label)
    daily(
        label + "_daily", data, tags, "standard", lambda r: r["scenario"] == "standard"
    )
    sums = defaultdict(list)
    for r in rows(label + ("_tickets" if alts else "_trades")):
        k = key(r, tags + " scenario")
        require(k in data and num(r, "start") <= num(r, "end"), k)
        sums[k].append(val(r, "net"))
    for k, x in sums.items():
        r = data[k]
        near(len(x), r["entries" if alts else "trades"], k)
        near(math.fsum(x), val(r, "final") - 1000, k)
        near(
            math.fsum(x) - sum(sorted(x)[-5:]),
            r["ex_best5" if alts else "outside_top5"],
            k,
        )
        COUNT["tickets"] += len(x)


def other_books():
    for r in rows("carry_accounts"):
        near(
            val(r, "cash"),
            1000
            + total(r, "gross_spot gross_perp funding")
            - total(r, "fee_spot fee_perp impact"),
            "carry",
        )
        COUNT["paths"] += 1
    for label in ("spot", "spot_promo"):
        for r in rows(label):
            near(
                val(r, "cash"), 1000 + val(r, "gross") - total(r, "fees impact"), label
            )
            COUNT["paths"] += 1
    for r in rows("dynamic_accounts"):
        near(
            val(r, "cash"),
            1000 + total(r, "within4 other") - val(r, "remaining_cost"),
            "dynamic",
        )
        COUNT["paths"] += 1
    for mode in ("history", "field"):
        if include("pair_" + mode + "_accounts"):
            for r in rows("pair_" + mode + "_accounts"):
                near(r["net"], val(r, "gross") - total(r, "fee impact"), mode)
                near(r["net"], total(r, "end_bn end_bf") - 1000, mode)
                COUNT["paths"] += 1
    for market in ("usdc", "bitfinex", "usdt"):
        label = "closing_" + market + "_accounts"
        if include(label):
            for r in rows(label):
                if r.get("status", "closed") == "closed":
                    pnl(r, check_clock=False)


def venue():
    data = account("venue", "asset venue rule period", count=4416)
    positions("venue", data, "asset venue rule", "year")
    fees = unique("no_print_priced", "asset venue rule charge")
    require(len(fees) == 378, "charge coverage")
    for k, r in fees.items():
        pnl(r)
        near(val(r, "fee"), val(r, "turnover") * val(r, "charge") / 10000, k)
        if r["original"] == "True":
            ref = data[k[:-1] + ("year", "standard")]
            for f in ("final", "fee", "trades", "turnover", "price", "stress"):
                near(r[f], ref[f], k)
    for r in rows("no_print_comparison"):
        near(r["requested"], total(r, "in_day censored"), "opportunities")
        near(r["entered"], total(r, "matched exit_missing"), "quotes")
    for r in rows("venue_depth_signals"):
        require(
            num(r, "common")
            <= num(r, "matched")
            <= num(r, "entered")
            <= num(r, "signals"),
            "depth",
        )
        if num(r, "common"):
            near(
                val(r, "net_bp"),
                total(r, "gross_bp funding_bp") - val(r, "fees_bp"),
                "depth",
            )
    for r in rows("exit_delays"):
        require(
            num(r, "over_300")
            <= num(r, "over_60")
            <= num(r, "waited")
            <= num(r, "closed"),
            "delays",
        )
    require(sum(num(r, "fills") for r in rows("halt")) == 0, "halted trades")


def touch_paths():
    a = account(
        "touch",
        "symbol rule",
        only=lambda r: r["scenario"] in ("standard", "fee_only", "touch", "one_more"),
        count=696,
    )
    pairs = unique("touch_matching", "symbol rule")
    require(len(pairs) == 58, "touch")
    for k, r in pairs.items():
        old = a[(*k, "standard")]
        new = a[(*k, "touch")]
        near(old["trades"], total(r, "shared lost"), k)
        near(new["trades"], total(r, "shared added"), k)
        near(r["added"], total(r, "absent size other_new"), k)
        near(r["lost"], total(r, "missing tiny other_old"), k)
        near(
            val(new, "final") - val(old, "final"),
            total(r, "added_net same_difference") - val(r, "lost_net"),
            k,
        )
    require(sum(1 for _ in rows("touch_bands")) == 348, "touch bands")


def spreads():
    scores = unique("spread_audit", "section other alignment part")
    require(len(scores) == 48, "spread scores")
    for k, r in scores.items():
        if r["alignment"] == "utc":
            require(num(r, "mismatched") == 0, k)
        if r["alignment"] == "row" and r["section"] == "default":
            near(r["published"], r["sharpe"], k, 5.1e-7)
            require(num(r, "count") == (60 if r["part"] == "train" else 58), k)
            require(
                num(r, "max_offset_days") == dict(ETH=432, LTC=0, XRP=868)[r["other"]],
                k,
            )
    if not include("spread_performance"):
        return
    a = unique("spread_performance", "rule period scenario")
    require(len(a) == 240, "spread paths")
    for k, r in a.items():
        near(
            1000 + total(r, "price funding") - total(r, "fee execution"), r["final"], k
        )
        near(r["signals"], total(r, "blocked skips empty trades"), k)
        near(r["trades"], total(r, "paired single"), k)
        require(0 <= num(r, "single") <= num(r, "unwind") <= num(r, "trades"), k)
        for col in ("funding_error", "cash_error", "capacity_error"):
            near(r[col], 0, k)
        near((val(r, "final") / 1000) ** (365 / num(r, "days")) - 1, r["cagr"], k)
        COUNT["paths"] += 1

    def series(r):
        return key(r, "rule period")

    seen = set()
    for k, stream in groupby(rows("spread_daily"), series):
        ref = a[(*k, "standard")]
        require(k not in seen, k)
        seen.add(k)
        peak = 1000.0
        draw = 0.0
        n = 0
        start = (date.fromisoformat(ref["start"]) - date(2021, 1, 1)).days
        for row in stream:
            require(num(row, "day") == start + n, k)
            balance = val(row, "nav")
            peak = max(peak, balance)
            draw = max(draw, 1 - balance / peak)
            n += 1
        near(n, ref["days"], k)
        near(balance, ref["final"], k)
        near(draw, ref["drawdown"], k)
        COUNT["days"] += n
    require(len(seen) == 30, "spread daily")
    trades = unique("spread_trades", "rule period id")
    visited = set()
    totals = defaultdict(Counter)
    last = {}
    for group, stream in groupby(
        rows("spread_fills"), lambda r: key(r, "rule period id")
    ):
        require(group in trades and group not in visited, group)
        visited.add(group)
        r = trades[group]
        ident = group[:2]
        ref = a[(*ident, "standard")]
        ta, tb = ref["leg_a"], ref["leg_b"]
        prior, previous, balance = last.get(ident, (-1, -1, 1000.0))
        require(num(r, "id") == prior + 1 and num(r, "minute") > previous, group)
        near(r["before"], balance, group)
        require(
            num(r, "entry") == num(r, "minute") + 1
            and num(r, "entry") < num(r, "request") <= num(r, "entry") + 240,
            group,
        )
        side = num(r, "side")
        require(abs(side) == 1, group)
        la = lb = 0
        for j, x in enumerate(stream):
            sa, sb = num(x, "da"), num(x, "db")
            now = num(x, "t")
            require(now > previous and (sa or sb), group)
            if j == 0:
                require(
                    now == num(r, "entry")
                    and sa == side * num(r, "qty_a")
                    and sb == -side * num(r, "qty_b"),
                    group,
                )
            else:
                require(
                    now >= num(r, "request") and side * sa <= 0 and side * sb >= 0,
                    group,
                )
            previous = now
            la += sa
            lb += sb
            require(la * side >= 0 and lb * side <= 0, group)
            p, q = val(x, "raw_a"), val(x, "raw_b")
            require(
                (p * sa < 0 or p == sa == 0) and (q * sb < 0 or q == sb == 0), group
            )

            def friction(coin, usd):
                return abs(usd) * (0.0001 if coin in ("BTC", "ETH") else 0.0003)

            ca, cb = friction(ta, p), friction(tb, q)
            near(ca + cb, x["impact"], group)
            near(abs(p - ca) * 0.0005, x["fee_a"], group)
            near(abs(q - cb) * 0.0005, x["fee_b"], group)
            near(abs(p - ca) + abs(q - cb), x["turnover"], group)
            balance += p + q + val(x, "funding") - total(x, "fee_a fee_b impact")
            near(balance, x["cash"], group)
            totals[ident].update(
                {
                    "orders": 1,
                    "legs": int(sa != 0) + int(sb != 0),
                    "execution": ca + cb,
                    "fee": total(x, "fee_a fee_b"),
                    "price": p + q,
                    "funding": val(x, "funding"),
                }
            )
        require(la == lb == 0 and previous == num(r, "exit"), group)
        near(balance, r["after"], group)
        last[ident] = (num(r, "id"), previous, balance)
        totals[ident]["trades"] += 1
    require(visited == set(trades), "spread tickets")
    for k, r in a.items():
        if k[1] in ("late", "whole") and k[2] == "standard":
            near(last.get(k[:2], (0, 0, 1000.0))[2], r["final"], k)
            for col in (
                "trades",
                "orders",
                "legs",
                "price",
                "execution",
                "fee",
                "funding",
            ):
                near(totals[k[:2]][col], r[col], k, 1e-5)
    COUNT["tickets"] += len(visited)


def historical_fees():
    rates = {
        "old": (4, 1),
        "old_only": (4, 0),
        "old_bnb": (3.6, 1),
        "bnb": (4.5, 1),
        "old_bnb_only": (3.6, 0),
    }
    ref = {}
    for coin in ("btc", "eth"):
        for suffix in ("", "_extra"):
            for r in rows(coin + suffix + "_performance"):
                if r["scenario"] == "standard":
                    k = key(r, "symbol rule period")
                    require(k not in ref, k)
                    ref[k] = r
    seen = set()
    for file in ("old_usdt", "discount_usdt"):
        for r in rows(file):
            k = key(r, "symbol rule period")
            case = r["scenario"]
            require((k, case) not in seen and k in ref and case in rates, k)
            seen.add((k, case))
            pnl(r)
            prior = ref[k]
            near(r["ref_final"], prior["final"], k)
            near(r["ref_fee"], prior["fee"], k)
            near(r["final"], total(r, "ref_final gain"), k)
            near(r["charge"], rates[case][0], k)
            near(r["slip"], rates[case][1], k)
            near(r["fee"], val(r, "turnover") * rates[case][0] * 1.0e-4, k)
            for p in ("", "ref_"):
                require(0 <= val(r, p + "max_30d") <= val(r, p + "max_31d") + 1.0e-6, k)
    require(len(seen) == len(ref) * len(rates), "fee paths")


def observed():
    cols = "symbol rule scenario"
    data = unique("observed_performance", cols)
    require(len(data) == 352, "observed accounts")
    ny = unique("observed_ny", "symbol stream slot")
    require(len(ny) == 198, "opening slots")
    signals = unique("observed_signals", "symbol rule stream decision")
    by = Counter()
    for k, r in signals.items():
        by[k[:3]] += 1
        require(num(r, "decision") <= num(r, "known") <= num(r, "decision") + 30000, k)
        if r["stream"] == "early":
            require(num(r, "decision") + 500 == num(r, "known"), k)
        if r["rule"] == "NY_ORB":
            num1 = ny[k[0], k[2], "0"]
            top = val(num1, "high")
            slot = (num(r, "decision") - num(num1, "end")) // 900000
            p = ny[k[0], k[2], str(slot)]
            require(1 <= slot <= 8 and num(p, "end") == num(r, "decision"), k)
            require(val(p, "open") <= top < val(p, "close") and num(r, "side") == 1, k)
            near(num1["low"], r["stop"], k)
    rates = defaultdict(list)
    for r in rows("observed_rates"):
        rates[r["symbol"]].append((num(r, "time"), val(r, "rate") * val(r, "mark")))
    fsize = Counter()
    fills = defaultdict(list)
    for r in rows("observed_fills"):
        k = key(r, cols)
        fills[k + (num(r, "trade"),)].append(r)
        fsize[k] += 1
    totals = defaultdict(Counter)
    end = {}
    for r in rows("observed_trades"):
        k = key(r, cols)
        a = data[k]
        env = (k[0], k[1], a["stream"], r["decision"])
        sig = signals[env]
        index = num(r, "trade")
        require(index == totals[k]["trades"], k)
        old, prior = end.get(k, (1000.0, 0))
        near(r["before"], old, k)
        require(num(r, "decision") >= prior, k)
        transit = num(a, "route")
        require(
            num(r, "known") == num(sig, "known") and num(r, "side") == num(sig, "side"),
            k,
        )
        require(
            num(r, "send")
            == max(num(r, "known"), num(r, "decision") + num(a, "minimum_delay")),
            k,
        )
        require(num(r, "entry") == num(r, "send") + transit, k)
        require(num(r, "received") >= num(r, "trigger") >= num(r, "entry"), k)
        require(
            num(r, "requested")
            == max(num(r, "received"), num(r, "entry") + transit) + transit,
            k,
        )
        step = val(a, "step")
        position = 0
        cash = old
        flow = fee = friction = funding = 0.0
        row = fills.pop(k + (index,))
        require(len(row) >= 2, k)
        previous = 0
        for i, x in enumerate(row):
            t = num(x, "time")
            require(t > previous and 0 <= t - num(x, "quote_time") <= 2000, k)
            units = num(x, "units")
            if i == 0:
                require(t == num(r, "entry") and units == num(r, "units"), k)
                require(abs(units) <= num(r, "want") and abs(units) > 0, k)
                near(x["paid"], r["entry_px"], k)
            else:
                require(
                    t >= num(r, "requested")
                    and position * units < 0
                    and abs(units) <= abs(position),
                    k,
                )
            charge = (
                -position
                * step
                * math.fsum(px for ms, px in rates[k[0]] if previous < ms <= t)
            )
            funding += charge
            raw = val(x, "price")
            paid = raw * (1 + math.copysign(val(a, "slip") / 10000, units))
            near(x["paid"], paid, k)
            amount = units * step
            near(x["turnover"], abs(amount * paid), k)
            near(x["fee"], abs(amount * paid) * 0.0005, k)
            near(x["execution"], amount * (paid - raw), k)
            near(x["raw"], -raw * amount, k)
            fee += val(x, "fee")
            friction += amount * (paid - raw)
            flow -= raw * amount
            cash += charge - amount * paid - val(x, "fee")
            position += units
            previous = t
        require(position == 0 and previous == num(r, "exit"), k)
        near(r["after"], cash, k)
        for col, val0 in (
            ("gross", flow),
            ("funding", funding),
            ("fee", fee),
            ("execution", friction),
        ):
            near(r[col], val0, k)
            totals[k][col] += val0
        end[k] = (cash, previous + transit)
        totals[k]["trades"] += 1
    for k, r in data.items():
        require(
            num(r, "fills") == fsize[k] and num(r, "trades") == totals[k]["trades"], k
        )
        require(num(r, "signals") == by[(k[0], k[1], r["stream"])], k)
        near(r["signals"], total(r, "official synthetic"), k)
        near(r["signals"], total(r, "same_signal extra"), k)
        near(data[k[0], k[1], "standard"]["signals"], total(r, "same_signal lost"), k)
        for col in ("gross", "funding", "fee", "execution"):
            near(r[col], totals[k][col], k)
        if r["status"] == "closed":
            near(
                r["signals"],
                total(r, "blocked under_min invalid no_book too_thin trades"),
                k,
            )
            near(r["final"], end.get(k, (1000.0, 0))[0], k)
            near(r["net"], val(r, "final") - 1000.0, k)
        else:
            require(r["status"] == "unclosed" and not r["final"], k)
            remaining = fills.pop(k + (num(r, "trades"),))
            require(
                sum(num(row, "units") for row in remaining) == num(r, "residual") != 0,
                k,
            )
            COUNT["unclosed"] += 1
    require(not fills, "observed orphan")
    COUNT["paths"] += len(data)
    COUNT["tickets"] += sum(r["trades"] for r in totals.values())


def standard_groups():
    for coin in ("btc", "eth"):
        for suffix, size in (("", 23), ("_extra", 11)):
            for extension, period in (("", "whole"), ("dec_", "december")):
                label = extension + coin + suffix
                if include(label + "_performance"):
                    a = account(label, "rule period")
                    require(
                        len([k for k in a if k[-2:] == (period, "standard")]) == size,
                        label,
                    )
                    positions(label, a, "rule", period)
    for symbol in ("btc", "eth"):
        label = "cascade_" + symbol
        if include(label + "_performance"):
            account(label, "asset source rule hold period")
    if include("orb_performance"):
        account("orb", "asset venue window period")
    if include("promo_performance"):
        account("promo", "asset rule period", "calendar", count=1760)
    if include("post_performance"):
        a = account(
            "post",
            "symbol rule period",
            only=lambda r: r["scenario"] in ("posted", "active"),
            count=1624,
        )
        for k, r in a.items():
            if k[-1] == "active":
                continue
            near(r["submitted"], total(r, "last_stale post_cross rested"), k)
            near(r["rested"], total(r, "expired first_penetration"), k)
            near(r["first_penetration"], total(r, "no_capacity trades"), k)
    if include("level_performance"):
        account(
            "level",
            "symbol rule period",
            only=lambda r: r["period"] == "late"
            and r["scenario"] in ("second", "minute", "defer", "wait10", "wait120"),
            count=324,
        )
        for r in rows("level_detection"):
            near(r["second"], total(r, "lost aligned changed"), "seconds")
            near(r["minute"], total(r, "minute_only aligned changed"), "minutes")
    if include("transfer_performance"):
        account("transfer", "asset venue band horizon", count=180)
    if include("clock_performance"):
        data = unique("clock_performance", "asset rule period scenario")
        audit = unique("clock_accounting", "asset rule period scenario")
        require(data.keys() == audit.keys(), "clock identities")
        for k, r in data.items():
            pnl(r)
            for x in ("nav_error", "cash_error", "trade_error", "funding_error"):
                near(audit[k][x], 0, k, 1e-6)


def grid_check():
    data = unique("grid_performance", "asset venue period rule scenario")
    require(len(data) == 144, "grid coverage")
    for k, r in data.items():
        end = 1000 + total(r, "gross funding carry") - total(r, "fees impact")
        near(r["final"], end, k, 2e-5)
        require((r["status"] == "closed") == (val(r, "position") == 0), k)
        if r["status"] == "closed":
            near(end - 1000, total(r, "paired_net forced_net cross_net"), k)
        COUNT["grid_paths"] += 1
    daily(
        "grid_daily",
        data,
        "asset venue period rule",
        "standard",
        lambda r: r["scenario"] == "standard",
    )


def source_rules():
    refs = list(rows("references", "sources"))
    for link in refs:
        require(link["link"].startswith("https://"), link["link"])
        dg = link["digest"]
        require(re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", dg), link["link"])
    require(
        {"X", "Reddit", "GitHub", "YouTube", "TradingView", "FMZ"}
        <= {r["platform"] for r in refs},
        "source types",
    )
    COUNT["references"] = len(refs)
    # Headers in public releases should not reveal a participant identifier.
    forbidden = {
        "wallet",
        "wallet_address",
        "address",
        "key",
        "trade_id",
        "user_id",
        "participant_id",
    }
    for sub in ("tables", "sources"):
        for p in (ROOT / sub).glob("*.csv*"):
            with (gzip.open if p.suffix == ".gz" else open)(
                p, "rt", encoding="utf-8", newline=""
            ) as stream:
                names = next(csv.reader(stream))
                require(
                    names and not (set(names) & forbidden),
                    (p.name, set(names) & forbidden),
                )
                require(len(set(names)) == len(names), p.name)


def queue():
    count = 0
    for r in rows("maker_days"):
        near(r["eligible"], total(r, "posted rejected"), "admission")
        near(r["posted"], total(r, "blank partial complete"), "rested")
        near(r["filled"], total(r, "partial complete"), "filled")
        require(num(r, "chased") <= num(r, "paired") <= num(r, "eligible"), "chased")
        count += 1
    require(count == 2840, "queue coverage")
    COUNT["queue_rows"] = count


def main():
    global STAGE
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--stage", action="store_true", help="developer check during production"
    )
    mode.add_argument(
        "--seal", action="store_true", help="write new SHA-256 list after all checks"
    )
    mode.add_argument("--hash", action="store_true", help="published file hashes only")
    opt = cli.parse_args()
    STAGE = opt.stage
    if not STAGE and not opt.seal:
        hashes()
    if not opt.hash:
        source_rules()
        old_paths()
        for label in ("alts", "cascade_alt", "open_peers"):
            multiple(label)
        other_books()
        venue()
        if include("maker_days"):
            queue()
        if include("grid_performance"):
            grid_check()
        standard_groups()
        if include("observed_performance"):
            observed()
        if include("discount_usdt"):
            historical_fees()
        if include("touch_performance"):
            touch_paths()
        if include("spread_audit"):
            spreads()
    if opt.seal:
        hashes(True)
    print(
        "STAGING" if STAGE else "OK",
        " ".join(f"{k}={v}" for k, v in sorted(COUNT.items())),
    )


if __name__ == "__main__":
    main()
