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


def local_links():
    checked = set()
    for name in ("README.md", "PLAN.md"):
        md = (ROOT / name).read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^ )\n]+)\)", md):
            if link.startswith(("https://", "#")):
                continue
            item = (ROOT / link.split("#")[0]).resolve()
            require(item.is_relative_to(ROOT.parent), link)
            require(
                (item.is_dir() if link.endswith("/") else item.is_file())
                and not item.is_relative_to(ROOT / "cache"),
                link,
            )
            checked.add(item)
    COUNT["local_links"] += len(checked)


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


def unique(label, cols, sub="tables"):
    data = {}
    for r in rows(label, sub):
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


def commission_history():
    """Rebuild the sensitivity on the dated standard orders, one leg at a time."""
    from statistics import median

    by_asset = unique("strategy_index", "asset rule")
    step = 0.001
    out = unique("fee_window", "symbol rule case")
    require(len(by_asset) == 58 and len(out) == 116, "fee range size")
    calendar = unique("fee_calendar", "case switch")
    d0 = date(2021, 1, 1).toordinal()
    early = date(2023, 6, 1).toordinal() - d0
    late = date(2026, 5, 2).toordinal() - d0
    days = range(early, late + 1)
    require(len(calendar) == 2 * len(days), "fee range days")
    grid = defaultdict(list)
    periods = [date.fromordinal(d0 + i).isoformat() for i in days]
    accounts = set()
    for coin in ("BTC", "ETH"):
        sym = coin + "USDT"
        for suffix in ("", "_extra"):
            base = coin.lower() + suffix
            tape = defaultdict(lambda: [0.0] * 2160)
            n = Counter()
            for r in rows(base + "_fills"):
                rule = r["rule"]
                if (coin, rule) in by_asset:
                    tape[rule][num(r, "second") // 86400] += (
                        step * abs(num(r, "lots")) * val(r, "price")
                    )
                    n[rule] += 1
            for r in rows(base + "_performance"):
                rule = r["rule"]
                if (
                    r["period"] != "whole"
                    or r["scenario"] != "standard"
                    or (coin, rule) not in by_asset
                ):
                    continue
                require((coin, rule) not in accounts and r["symbol"] == sym, rule)
                accounts.add((coin, rule))
                weights = tape[rule]
                amount = math.fsum(weights)
                near(r["turnover"], amount, rule)
                for case, discount in [("regular", 1.0), ("bnb", 0.9)]:
                    k = sym, rule, case
                    ref = out[k]
                    require(
                        num(ref, "fills") == n[rule]
                        and num(ref, "days") == 2160
                        and num(ref, "dates") == len(days),
                        k,
                    )
                    near(ref["turnover"], amount, k)
                    near(ref["fee"], amount * 0.0005, k)
                    near(ref["standard"], r["final"], k)
                    balance = (
                        val(r, "final")
                        + amount * 0.0005
                        - discount
                        * (amount * 0.0005 - 0.0001 * math.fsum(weights[:early]))
                    )
                    wins = []
                    for i, (tag, d) in enumerate(zip(periods, days)):
                        if i:
                            balance += weights[d - 1] * discount * 0.0001
                        grid[case, tag].append((balance, sym, rule))
                        if balance > 1000:
                            wins.append(tag)
                        if i == 0:
                            near(balance, ref["early"], k)
                        if tag == "2024-04-29":
                            near(balance, ref["middle"], k)
                    near(balance, ref["late"], k)
                    near(balance - 1000, ref["peak_net"], k)
                    near((balance / 1000) ** (365 / 2160) - 1, ref["peak_cagr"], k)
                    for level, save in [
                        ("early", "min_saved"),
                        ("middle", "mid_saved"),
                        ("late", "max_saved"),
                    ]:
                        near(val(ref, level) - val(r, "final"), ref[save], k)
                    require(
                        len(wins) == num(ref, "profitable")
                        and (wins[0] if wins else "") == ref["first_positive"],
                        k,
                    )
    require(set(by_asset) == accounts and set(calendar) == set(grid), "fee curve set")
    for k, g in grid.items():
        q = calendar[k]
        amount, sym, rule = max(g)
        require(
            len(g) == 58
            and (sym, rule) == key(q, "asset rule")
            and num(q, "profitable") == sum(x[0] > 1000 for x in g),
            k,
        )
        near(q["final"], amount, k)
        near(q["median"], median(x[0] for x in g), k)
    COUNT["switch_scenarios"] += len(grid)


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


def observed_missing():
    x = sorted(rows("observed_missed"), key=lambda r: num(r, "wait_ms"))
    require(len(x) >= 2 and num(x[0], "wait_ms") == 500, "decision trace")
    a, b = x[0], x[-1]
    require(not num(a, "condition") and num(b, "condition"), "decision change")
    cols = "symbol rule decision"
    base = key(b, cols)
    signals = unique("observed_signals", cols + " stream")
    keyset = {k[:-1] for k in signals if k[-1] == "native"}
    seen = {k[:-1] for k in signals if k[-1] == "early"}
    require(keyset - seen == {base} and not seen - keyset, "all decision changes")
    k = signals[base + ("native",)]
    near(k["close"], b["close"], base)
    require(num(k, "known") - num(k, "decision") == num(b, "wait_ms"), base)
    for i, r in enumerate(x):
        require(key(r, cols) == base and r["rule"] == "RECLAIM", base)
        require(num(r, "official") == int(i == len(x) - 1), base)
        if i:
            require(
                num(r, "wait_ms") > num(x[i - 1], "wait_ms")
                and num(r, "received") >= num(x[i - 1], "received"),
                base,
            )
        near(total(r, "received later"), total(a, "received later"), base)
        for f in (
            "low_before",
            "support",
            "prior_peak_sell",
            "sell_before",
            "volume_before",
        ):
            near(r[f], a[f], base)
        cond = (
            val(r, "low_before") < val(r, "support") < val(r, "close")
            and val(r, "open") < val(r, "close")
            and val(r, "volume") < val(r, "volume_before")
            and val(r, "sell_before") > val(r, "prior_peak_sell")
        )
        require(num(r, "condition") == int(cond), base)
        require(
            num(r, "latest_trade_ms")
            <= num(r, "latest_published_ms")
            <= num(r, "wait_ms"),
            base,
        )
    COUNT["decision_trace"] += len(x)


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


def public_costs(months=7):
    sample = unique("public_participants", "asset period group")
    follow = unique("public_follow", "asset next_month group")
    roles = unique("public_role_costs", "asset period sample size role")
    require(len(sample) == 2 * (months * 9 + 5), "participant panels")
    require(len(follow) == 2 * 10 * months, "participant links")
    for k, r in sample.items():
        n = num(r, "n")
        require(n >= num(r, "distinct") and n >= total(r, "positive negative"), k)
        require(n >= num(r, "both_roles") >= num(r, "liquidation_flags"), k)
        near(r["net"], total(r, "gross funding") - val(r, "fees"), k, 0.01)
        near(r["volume"], total(r, "taker_volume maker_volume"), k, 0.01)
        if n > 0:
            near(r["share"], val(r, "positive") / n, k)
            near(r["actual_fee_bp"], val(r, "fees") / val(r, "volume") * 1e4, k)
        if k[-1] == "primary":
            require(n == num(r, "flat") and num(r, "cycles") >= n * 10, k)
            if k[1] == "pooled":
                subs = [
                    v
                    for z, v in sample.items()
                    if z[0] == k[0] and z[1] != "pooled" and z[2] == k[2]
                ]
                for col in (
                    "n",
                    "positive",
                    "negative",
                    "before_fees",
                    "cycles",
                    "liquidation_flags",
                    "fees",
                    "net",
                ):
                    near(r[col], math.fsum(val(x, col) for x in subs), k, 0.01)
    for k, r in roles.items():
        n = num(r, "observations")
        require(n >= 20 and n >= num(r, "unique") and n >= num(r, "liquidated"), k)
        require(num(r, "positive_0") == num(r, "positive_before_fee"), k)
        require(
            num(r, "realized_positive")
            == num(r, "positive_before_fee")
            - num(r, "fees_lost")
            + num(r, "fees_saved"),
            k,
        )
        vals = [num(r, "positive_" + label) for label in "0 1 2 4 4_5 5 6 8 12".split()]
        require(
            n >= max(vals) and min(vals) >= 0 and vals == sorted(vals, reverse=True), k
        )
        if k[2] == "intraday" and k[3] == "all" and k[4] == "all":
            s = sample[k[0], k[1], "primary"]
            for x, y in (
                ("positive", "realized_positive"),
                ("distinct", "unique"),
                ("liquidation_flags", "liquidated"),
                ("before_fees", "positive_before_fee"),
                ("n", "observations"),
                ("flat5_positive", "positive_5"),
            ):
                near(s[x], r[y], k)
            near(s["net"], r["net"], k, 0.001)
    for k, r in follow.items():
        n = num(r, "n")
        require(
            n == total(r, "inconsistent assessed")
            and num(r, "assessed") >= total(r, "positive negative"),
            k,
        )
        if n:
            near(num(r, "positive") / n, r["lower_unknowns_as_loss"], k)
            near(total(r, "positive inconsistent") / n, r["upper_unknowns_as_win"], k)
        if k[-1] == "all":
            u, v = (follow[k[0], k[1], g] for g in ("winners", "others"))
            for col in (
                "n",
                "assessed",
                "active",
                "retained",
                "positive",
                "negative",
                "sum_next",
            ):
                near(r[col], val(u, col) + val(v, col), k, 0.01)
            if k[1] != "pooled":
                prior = "2026-%02d" % (int(k[1][-2:]) - 1)
                m = sample[k[0], prior, "primary"]
                near(r["n"], m["n"], k)
                near(u["n"], m["positive"], k)
    COUNT["public_groups"] += len(sample) + len(follow) + len(roles)


def public_followup():
    sample = unique("public_participants", "asset period group")
    half = unique("public_half", "asset group")
    for k, r in half.items():
        n = num(r, "initial")
        require(n >= 20 and n == total(r, "unknown verified"), k)
        require(num(r, "verified") == total(r, "active stopped"), k)
        require(n >= num(r, "positive") >= num(r, "both") >= num(r, "all_six"), k)
        require(num(r, "active") >= num(r, "every_month") >= num(r, "all_six"), k)
        near(r["total_net"], total(r, "gross funding") - val(r, "paid"), k, 0.01)
        near(r["sign_low"], num(r, "positive") / n, k)
        near(r["sign_high"], total(r, "positive unknown") / n, k)
        if k[1] in ("all", "profit", "loss"):
            col = {"all": "n", "profit": "positive", "loss": "negative"}[k[1]]
            near(n, sample[k[0], "2026-01", "primary"][col], k)
    for r in rows("public_continuity"):
        if r["case"] == "registered":
            require(0 <= val(r, "p_repeat") <= val(r, "holm") <= 1.00000001, r["case"])
    COUNT["public_groups"] += len(half)


def choices():
    from datetime import timedelta

    plan = unique("choice_plan", "month")
    require(
        len(plan) == 24 and min(plan) == ("2025-01",) and max(plan) == ("2026-12",),
        "choice dates",
    )
    scores = unique("choice_scores", "month symbol rule")
    compare = unique("choice_comparison", "month symbol rule")
    summary = unique("choice_summary", "month")
    seen = set()
    for (tag,), p in plan.items():
        when = date.fromisoformat(tag + "-01")
        start, stop = when - timedelta(days=181), when - timedelta(days=1)
        require(key(p, "train_start train_stop") == (str(start), str(stop)), tag)
        eligible = []
        for (t, sym, rule), r in scores.items():
            if t != tag:
                continue
            require(
                key(r, "train_start train_stop") == (str(start), str(stop))
                and r["published"] < str(start),
                tag,
            )
            if num(r, "trades") >= 10:
                eligible.append((-val(r, "final"), sym, rule, num(r, "trades")))
        eligible.sort()
        require(len(eligible) == num(p, "eligible"), tag)
        active = bool(eligible) and eligible[0][0] < -1000
        if eligible:
            near(p["best_final"], -eligible[0][0], tag)
            require(num(p, "best_trades") == eligible[0][-1], tag)
        require(
            key(p, "symbol rule") == (eligible[0][1:3] if active else ("CASH", "CASH")),
            tag,
        )
        if tag == "2026-12":
            continue
        a = summary[(tag,)]
        n = math.ceil(len(eligible) / 5)
        v = []
        for i, (net, sym, rule, _) in enumerate(eligible):
            k = (tag, sym, rule)
            row = compare[k]
            seen.add(k)
            require(
                num(row, "rank") == i + 1
                and row["bucket"]
                == (
                    "first" if i < n else "last" if i >= len(eligible) - n else "middle"
                ),
                k,
            )
            near(val(row, "train_final"), -net, k)
            v.append(val(row, "next_final"))
        from statistics import median

        require(num(a, "positive") == sum(x > 1000 for x in v), tag)
        near(median(v), a["median"], tag)
        near(math.fsum(v[:n]) / n, a["first_avg"], tag)
        near(math.fsum(v[-n:]) / n, a["last_avg"], tag)
    require(set(compare) == seen and len(summary) == 23, "choice eligible list")
    COUNT["training"] += len(scores)
    prior = {}
    for prefix in ("choice", "choice_dec"):
        if not include(prefix + "_performance"):
            continue
        months = unique(prefix + "_months", "period scenario month")
        stats = unique(prefix + "_performance", "period scenario")
        require(len(stats) == (6 if prefix == "choice" else 12), prefix)
        days = unique(prefix + "_daily", "period scenario date")
        records = unique(prefix + "_trades", "period scenario month ticket")
        count = Counter()
        inventory = Counter()
        fills = Counter()
        pnl_map = Counter()
        for f in rows(prefix + "_fills"):
            k = key(f, "period scenario month")
            a = k + (f["trade"],)
            require(a in records and num(f, "second") >= num(f, "request"), a)
            qty = num(f, "lots") * 0.001
            price, ref = val(f, "price"), val(f, "reference")
            fee, slip = {"gross": (0, 0), "low_fee": (4.5, 0), "stress": (5, 7)}.get(
                k[1], (5, 1)
            )
            near(price, ref * (1 + math.copysign(slip, qty) / 1e4), k)
            near(val(f, "fee"), abs(price * qty) * fee / 1e4, k)
            inventory[a] += num(f, "lots")
            pnl_map[a] -= qty * price + val(f, "fee")
            fills[k] += 1
        require(not any(inventory.values()) and set(inventory) == set(records), prefix)
        for k, r in records.items():
            count[k[:3]] += 1
            near(r["net"], pnl_map[k] - val(r, "paid") + val(r, "received"), k)
            near(r["net"], val(r, "after") - val(r, "before"), k)
            require(key(r, "symbol rule") == key(plan[(k[2],)], "symbol rule"), k)
        for k, r in stats.items():
            selected = sorted(t for t in months if t[:2] == k)
            require(
                len(selected) == num(r, "months") == (23 if k[0] == "late" else 1), k
            )
            cash = prior[k[1]] if k[0] == "continue" else 1000.0
            near(r["start_nav"], cash, k)
            for mk in selected:
                a = months[mk]
                near(a["start_nav"], cash, mk)
                require(key(a, "symbol rule") == key(plan[(mk[2],)], "symbol rule"), mk)
                require(
                    count[mk] == num(a, "trades") and fills[mk] == num(a, "fills"), mk
                )
                nav = sorted(t for t in days if t[:2] == k and t[2][:7] == mk[2])
                require(len(nav) == num(a, "days"), mk)
                for dk in nav:
                    d = days[dk]
                    cash += val(d, "cash_delta")
                    near(cash + val(d, "carry"), d["nav"], dk)
                near(a["final"], cash, mk)
                require(num(days[nav[-1]], "open") == 0, mk)
                if a["symbol"] == "CASH":
                    near(a["net"], 0, mk)
                    require(not fills[mk], mk)
            near(r["final"], cash, k)
            near(r["net"], total(r, "gross funding") - total(r, "cost fee"), k)
            near(r["net"], cash - val(r, "start_nav"), k)
            near(r["stress"], max(val(months[t], "stress") for t in selected), k)
            require(num(r, "days") == (699 if k[0] == "late" else 27), k)
            if k[0] == "late":
                prior[k[1]] = cash
        COUNT.update(paths=len(stats), tickets=len(records), fills=sum(fills.values()))


def realtime(minutes=705):
    bars = unique("field_bars", "symbol")
    streams = unique("field_streams", "stream symbol")
    require(len(bars) == 11 and len(streams) == 55, "field symbols")
    for (s,), r in bars.items():
        require(num(r, "expected") == minutes and num(r, "rest") <= minutes, s)
        require(
            num(r, "any_diff")
            <= num(r, "paired")
            <= num(r, "unique")
            <= num(r, "received"),
            s,
        )
        a = streams["bar", s]
        require(num(a, "low_over_2s") <= num(a, "over_2s") <= num(a, "high_over_2s"), s)
    early = unique("early_bars", "symbol clock wait_ms")
    require(len(early) == 209, "reconstructed bars")
    for k, r in early.items():
        require(num(r, "expected") == minutes and num(r, "rest") <= minutes, k)
        near(r["active"], total(r, "available empty"), k)
        require(
            0
            <= num(r, "all_exact")
            <= num(r, "ohlc_exact")
            <= num(r, "close_exact")
            <= num(r, "available"),
            k,
        )
        require(num(r, "mixed_exact") <= num(r, "mixed_close") <= num(r, "active"), k)
        require(total(r, "added native") <= num(r, "active"), k)
    quotes = unique("field_quotes", "symbol delay_ms clock")
    prices = unique("field_orders", "symbol delay_ms side amount depth")
    require(len(quotes) == 165 and len(prices) == 440, "live book counts")
    for k, r in prices.items():
        near(r["bars"], total(r, "rejected stale_or_missing insufficient paired"), k)
        require(0 <= num(r, "over7") <= num(r, "over1") <= num(r, "paired"), k)
        if num(r, "paired"):
            require(val(r, "mean_cost_bp") >= -1e-8, k)
    keys = "symbol signal outbound_ms depth policy"
    costs = unique("timing_live", keys)
    require(len(costs) == 440, "real-time signal coverage")
    roll = defaultdict(Counter)
    sums = "priced sum_net sum_stress positive sum_mid sum_cross sum_fee same entry_saved sum_difference entry_abs".split()
    for r in rows("timing_blocks"):
        k = key(r, keys)
        require(
            k in costs and val(r, "depth") == 0.5 and val(r, "outbound_ms") == 100, k
        )
        roll[k].update({name: val(r, name) for name in sums})
    require(len(roll) == 110, "matched subsets")
    for k, r in costs.items():
        near(
            r["expected"],
            total(r, "no_schedule near_funding stale_size rejected eligible"),
            k,
        )
        near(r["eligible"], total(r, "no_direction wanted"), k)
        near(
            r["wanted"],
            total(r, "stale_entry small_entry stale_exit small_exit pairs"),
            k,
        )
        require(
            num(r, "same") <= num(r, "both") <= num(r, "pairs") == num(r, "priced"), k
        )
        near(val(r, "sum_net") - val(r, "sum_stress"), val(r, "sum_fee") / 5, k)
        require(
            val(r, "sum_cross") >= -1e-6
            and abs(val(r, "entry_saved")) <= val(r, "entry_abs") + 1e-6,
            k,
        )
        if k in roll:
            for name in sums:
                near(roll[k][name], r[name], (k, name))
        if r["policy"] == "two":
            near(r["sum_difference"], 0, k)
            near(r["entry_saved"], 0, k)
    COUNT["field_bars"] = sum(num(r, "paired") for r in bars.values())
    COUNT["timing"] = len(costs)


def timing_guard(hours=9, decisions=523):
    """Match the two clocks by hour; do not impute unpriced event returns."""
    cols = "symbol signal policy hour_utc"
    ref = unique("timing_blocks", cols)
    parts = unique("timing_guard", "clock " + cols)
    require(len(parts) == 4 * len(ref) == 4 * 110 * hours, "receipt clocks")
    counts = "same opposite a_only_quiet a_only_unpriced b_only_quiet b_only_unpriced neither"
    clips = Counter()
    for k, r in parts.items():
        clock, s, flag, method, hour = k
        require(clock in {"low", "center", "high", "reported"} and k[1:] in ref, k)
        clips[k[:-1]] += num(r, "expected")
        base = parts[clock, s, flag, "two", hour]
        require(all(num(r, c) >= 0 for c in counts.split()), k)
        near(r["eligible"], total(r, counts), k)
        require(0 <= num(r, "removed") <= num(r, "expected") - num(r, "eligible"), k)
        for c in ("eligible", "expected", "removed", "b_n", "b_net"):
            near(r[c], base[c], (k, c))
        for side in ("a", "b"):
            q = side + "_only_quiet"
            u = side + "_only_unpriced"
            near(r[side + "_n"], total(r, "same opposite " + q + " " + u), k)
            pieces = ("same_" + side, "opposite_" + side, q, u)
            near(r[side + "_net"], math.fsum(val(r, c + "_net") for c in pieces), k)
            for tag, c in zip(pieces, ("same", "opposite", q, u), strict=True):
                if not num(r, c):
                    near(r[tag + "_net"], 0, k)
        if method == "two":
            near(r["same"], r["a_n"], k)
            near(r["same"], r["b_n"], k)
            near(r["a_net"], r["b_net"], k)
        if clock == "reported":
            actual = ref[k[1:]]
            near(r["a_net"], actual["sum_net"], k)
            near(r["a_n"], actual["priced"], k)
            near(r["same"], actual["same"], k)
            near(total(r, "same opposite"), actual["both"], k)
            delta = val(r, "same_a_net") - val(r, "same_b_net")
            near(delta, actual["sum_difference"], k)
            near(
                delta + val(r, "opposite_a_net") - val(r, "opposite_b_net"),
                actual["sum_unconditional"],
                k,
            )
    require(len(clips) == 440 and set(clips.values()) == {decisions}, "clock durations")
    COUNT["clock_blocks"] += len(parts)


def pulse_timestamps():
    """Rebuild the six receipt masks and link hourly totals to the paired costs."""
    start = 1798539300000
    syms = [coin + q for coin in ("BTC", "ETH") for q in ("USDT", "USDC", "F0:USTF0")]
    ages = list(rows("pulse_ages"))
    stats = unique("pulse_coverage", "unit")
    obs = unique("pulse_timestamps", "clock amount symbol")
    require((len(ages), len(stats), len(obs)) == (18000, 10, 12), "pulse grid")
    by_symbol = defaultdict(list)
    by_slot = Counter()

    def percentile(seq, p):
        a = sorted(seq)
        i = (len(a) - 1) * p
        lo, hi = math.floor(i), math.ceil(i)
        return a[lo] + (i - lo) * (a[hi] - a[lo])

    for j in range(10):
        summary = stats[str(j),]
        require(num(summary, "begin") == start + 3600000 * j, "pulse hour boundary")
        counts = Counter()
        lags = []
        for i in range(1800 * j, 1800 * (j + 1)):
            a = ages[i]
            t = start + i * 2000
            require(num(a, "sample") == t, i)
            got = {s: num(a, s) for s in syms if a[s]}
            require(all(x >= 0 for x in got.values()), i)
            for s, x in got.items():
                by_symbol[s].append(x)
            require(bool(got) == bool(a["sampling_ms"]), i)
            counts["total"] += 1
            by_slot[t // 600000 * 600000] += len(got)
            if got:
                lag = num(a, "sampling_ms")
                require(0 <= lag <= 500, i)
                lags.append(lag)
            if len(got) == 6:
                counts["complete"] += 1
                for m in (1, 5):
                    counts[f"fresh_{m}s"] += max(got.values()) <= m * 1000
            else:
                counts["incomplete" if got else "absent"] += 1
        for c in ("total", "complete", "incomplete", "absent", "fresh_1s", "fresh_5s"):
            require(num(summary, c) == counts[c], (j, c))
        for c, p in (("median_lag", 0.5), ("p95_lag", 0.95)):
            near(summary[c], percentile(lags, p), (j, c))
    parts = Counter()
    for r in rows("pulse_capture", "sources"):
        require(0 <= num(r, "used") <= num(r, "rows"), r)
        parts[num(r, "slot")] += num(r, "used")
    require(parts == by_slot, "pulse archive rows")
    for (_, _, s), r in obs.items():
        require(num(r, "observed") == len(by_symbol[s]) and num(r, "invalid") == 0, s)
        for q in (50, 95, 99):
            near(r[f"age_ms_p{q}"], percentile(by_symbol[s], q / 100), (s, q))
    cols = "clock asset amount side depth max_age symbol"
    blocks = unique("pulse_blocks", cols + " unit")
    require(len(blocks) == 240, "pulse hour count")
    for k, r in unique("pulse", cols).items():
        s = r["symbol"]
        require(num(r, "observed") == num(r, "valid") == len(by_symbol[s]), k)
        limit = num(r, "max_age") * 1000
        near(r["fresh"], sum(a <= limit for a in by_symbol[s]), k)
        near(r["fresh"], total(r, "admitted minimum"), k)
        near(r["admitted"], total(r, "own short"), k)
        if r["depth"] != "1" or limit != 5000:
            continue
        parts = [blocks[k + (str(i),)] for i in range(10)]
        for i, a in enumerate(parts):
            require(num(a, "unit_start_ms") == start + i * 3600000, k)
        n = sum(num(a, "matched") for a in parts)
        near(r["matched"], n, k)
        near(r["cheaper_blocks"], sum(val(a, "diff_sum") < 0 for a in parts), k)
        for c in ("net", "diff"):
            near(r[c + "_bp_mean"], math.fsum(val(a, c + "_sum") for a in parts) / n, k)
    COUNT["pulse_samples"] += len(ages)


def cross_venue(samples=18000):
    fees = unique("pulse", "clock asset amount side depth max_age symbol")
    require(len(fees) == 96, "cost coverage")
    for k, r in fees.items():
        require(num(r, "requested") == samples, k)
        require(
            0 <= num(r, "matched") <= num(r, "own") <= num(r, "admitted") <= samples, k
        )
        require(total(r, "cheaper ties") <= num(r, "matched"), k)
        if num(r, "matched"):
            require(val(r, "net_bp_mean") >= val(r, "cross_bp_mean") - 1e-8, k)
    for name in ("history", "field"):
        accounts = unique("pair_" + name + "_accounts", "asset date case threshold")
        require(len(accounts) == (30 if name == "field" else 330), name)
        orders = Counter()
        profit = Counter()
        for r in rows("pair_" + name + "_orders"):
            k = key(r, "asset date case threshold")
            orders[k] += 1
            near(
                val(r, "arrival") - val(r, "decision"),
                1000 * val(accounts[k], "delay"),
                k,
            )
            near(r["pnl"], val(r, "gross") - total(r, "fee impact"), k)
            profit[k] += val(r, "pnl")
        for k, r in accounts.items():
            near(r["sent"], total(r, "rounds one_leg miss"), k)
            near(r["rounds"], total(r, "complete partial_pair"), k)
            near(r["sent"], orders[k], k)
            near(r["net"], val(r, "gross") - total(r, "fee impact"), k)
            near(r["net"], profit[k], k)
            near(val(r, "net") + 1000, total(r, "end_bn end_bf"), k)
        COUNT["pair_paths"] += len(accounts)


def speeds(kinds=3, raw=True):
    cols = "asset hold lag period"
    a = unique("first_results", cols)
    b = unique("first_pairs", cols)
    bands = unique("first_bounds", "asset hold lag block")
    require(
        a.keys() == b.keys() and len(a) == 30 * kinds and len(bands) == 20 * kinds,
        "event panels",
    )
    for k, r in a.items():
        p = b[k]
        other = a[k[:2] + ("10", k[-1])]
        near(r["signals"], total(r, "entered no_print thin"), k)
        near(r["entered"], total(r, "roundtrip unresolved"), k)
        near(r["roundtrip"], total(p, "both other_only"), k)
        near(other["roundtrip"], total(p, "both main_only"), k)
        if num(r, "roundtrip"):
            near(r["frictionless"], total(r, "gross funding"), k)
            require(val(r, "net") <= val(r, "fee_only") <= val(r, "frictionless"), k)
        if num(p, "both"):
            near(p["difference"], val(p, "other_mean") - val(p, "main_mean"), k)
            if k[2] == "10":
                near(p["saved_entry"], 0, k)
                near(p["difference"], 0, k)
        if k[-1] == "whole":
            for j in (
                "signals",
                "roundtrip",
                "unresolved",
                "entered",
                "partial",
                "no_print",
                "thin",
            ):
                near(r[j], sum(num(a[k[:-1] + (t,)], j) for t in ("y25", "y26")), k)
            for block in ("30", "90"):
                band = bands[k[:-1] + (block,)]
                for col in ("free", "net", "saved", "difference"):
                    require(val(band, col + "_low") <= val(band, col + "_high"), k)
    COUNT["impact_groups"] += len(a)
    if raw and include("first_raw"):
        x = unique("first_raw", "asset hold lag stress_date method")
        for k, r in x.items():
            near(r["complete_agg"], total(r, "both only_agg"), k)
            near(r["complete_raw"], total(r, "both only_raw"), k)
            require(num(r, "over1") <= num(r, "changed") <= num(r, "both"), k)
            if num(r, "both"):
                near(r["diff"], val(r, "mean_raw") - val(r, "mean_agg"), k)
                require(abs(val(r, "entry_saved")) <= val(r, "entry_abs") + 1e-8, k)
        COUNT["impact_raw"] += len(x)


def first_ledgers():
    keys = "lag hold period scenario"
    ledger = unique("first_cash_results", keys)
    first = unique("first_results", "asset lag hold period")
    require(len(ledger) == 150, "first account panels")
    days = defaultdict(list)
    for r in rows("first_cash_daily"):
        days[key(r, keys)].append(r)
    require(days.keys() == ledger.keys(), "fixed account calendar")
    for k, r in ledger.items():
        d = days[k]
        require(len(d) == {"whole": 487, "y25": 153, "y26": 334}[k[2]], k)
        nav = 1000
        high = 1000
        for j, q in enumerate(d):
            require(num(q, "day") == num(d[0], "day") + j, k)
            nav += val(q, "change")
            near(q["nav"], nav, k)
            require(val(q, "low") - 1e-6 <= nav <= val(q, "high") + 1e-6, k)
            high = max(high, val(q, "high"))
            require(val(q, "stress") <= 1 - val(q, "low") / high + 1e-6, k)
        near(r["final"], nav, k)
        near(r["pnl"], nav - 1000, k)
        near(r["pnl"], sum(val(q, "realized") for q in d), k)
        near(r["signals"], total(r, "entries paused busy full empty"), k)
        near(r["entries"], sum(num(q, "entries") for q in d), k)
        near(r["peak_ratio"], max(val(q, "ratio") for q in d), k)
        near(r["peak_mark"], max(val(q, "exposure") for q in d), k)
        near(r["stress"], max(val(q, "stress") for q in d), k)
        near(r["best"], max(val(q, "change") for q in d), k)
        near(r["worst"], min(val(q, "change") for q in d), k)
        near(r["outside_best_day"], nav - 1000 - val(r, "best"), k)
        near(
            r["weighted_bp"],
            1e4 * val(r, "unlimited_pnl") / val(r, "unlimited_value"),
            k,
        )
        require(num(r, "peak_slots") <= 8, k)
        if k[2] == "whole":
            ref = first[("alts",) + k[:3]]
            near(r["equal_bp"], ref[k[-1]], k)
            near(r["signals"], ref["signals"], k)
            near(r["unlimited_value"], ref["filled"], k)
        if r["cagr"]:
            near(r["cagr"], (nav / 1000) ** (365 / len(d)) - 1, k)
    orders = defaultdict(list)
    for r in rows("first_cash_orders"):
        k = key(r, "lag hold") + ("whole", "net")
        orders[k].append(r)
        px = val(r, "px")
        side = num(r, "side")
        near(r["profit"], val(r, "net") * val(r, "filled") / 1e4, k)
        i = 1 + side * 0.0003
        o = (1 - side * 0.0003) * val(r, "out") / px
        near(r["net"], 1e4 * side * (o - i) + val(r, "funding") - 5 * (i + o), k)
    require(len(orders) == 10, "first account transactions")
    for k, g in orders.items():
        book = ledger[k]
        near(book["entries"], len(g), k)
        near(book["traded"], sum(val(q, "filled") for q in g), k)
        profit = sorted(val(q, "profit") for q in g)
        near(book["pnl"], math.fsum(profit), k)
        near(book["outside_top5"], math.fsum(profit[:-5]), k)
        seen = set()
        held = {}
        prev = -1
        for q in g:
            t = num(q, "entry")
            end = num(q, "done")
            held = {s: y for s, y in held.items() if y >= t}
            require(q["event"] not in seen and q["symbol"] not in held, k)
            require(
                0 <= end - t - 60 * int(k[1]) < 300 and t >= prev and len(held) < 8, k
            )
            held[q["symbol"]] = end
            prev = t
            seen.add(q["event"])
    COUNT["first_accounts"] += len(ledger)
    COUNT["first_tickets"] += sum(map(len, orders.values()))


def crash_details():
    cols = "event lag hold"
    x = unique("first_crash", cols)
    require(len(x) == 570 and len({k[0] for k in x}) == 57, "extreme event grid")
    ref = {key(r, cols): r for r in rows("first_cash_orders") if r["day"] == "1743"}
    counts = Counter()
    for k, r in x.items():
        cost = r["order"]
        slots = num(r, "occupied")
        require(0 <= slots <= 8 and (cost != "full" or slots == 8), k)
        require((r["in_cash"] == "True") == (k in ref), k)
        require((cost == "placed" and val(r, "filled") > 0) == (k in ref), k)
        require(0 < val(r, "mark_low") <= val(r, "mark_high"), k)
        if k[1] != "bar":
            gap = num(r, "submit_ms") - num(r, "cross_ms") - int(k[1]) * 1000
            require(0 <= gap < 1000, k)
        if k in ref:
            near(r["net"], ref[k]["net"], k)
            near(r["filled"], ref[k]["filled"], k)
        for tag in ("", "trades_", "same_aggressor_"):
            require((val(r, tag + "filled") > 0) == bool(r[tag + "net"]), k)
            counts[(k[1], k[2], tag)] += bool(r[tag + "net"])
    for q in rows("first_raw"):
        if q["asset"] == "alts" and q["stress_date"] == "True":
            near(q["complete_agg"], counts[q["lag"], q["hold"], ""], "crash aggregate")
            near(
                q["complete_raw"],
                counts[q["lag"], q["hold"], q["method"] + "_"],
                "crash raw",
            )
    COUNT["crash_details"] += len(x)


def corrections():
    calendar = unique("repair_days", "symbol day")
    applied = unique("repair_changes", "symbol day")
    records = {
        (r["symbol"], r["day"], r["kind"]): r
        for r in rows("repair_archives", "sources")
    }
    require(len(records) == 2 * len(calendar), "abnormal dates")
    keep = set()
    for k, r in calendar.items():
        selected = "original"
        for kind in ("trades", "aggTrades"):
            f = records[k + (kind,)]
            if f["status"] == "ok":
                require(re.fullmatch("[0-9a-f]{64}", f["sha256"]), k)
            if num(r, kind + "_eligible") and selected == "original":
                require(
                    not total(
                        f,
                        "invalid pre post reverse duplicates reverse_id aggregate_gaps",
                    ),
                    k,
                )
                require(num(r, kind + "_unmatched") == 0, k)
                require(
                    (
                        num(r, kind + "_mismatch") == 0
                        if kind == "trades"
                        else val(r, kind + "_close_bp") <= 1
                    ),
                    k,
                )
                selected = kind
        require(r["chosen"] == selected, k)
        if selected != "original":
            keep.add(k)
            b = applied[k]
            require(b["source"] == selected, k)
            near(
                val(b, "original") + val(b, "new") - val(b, "lost"), b["replacement"], k
            )
    require(keep == set(applied), "repair choices")
    data = unique("repair_performance", "symbol period rule variant")
    require(len(data) == 464, "recovery paths")
    extra = unique("repair_incremental", "symbol day")
    additional = set()
    for k, r in calendar.items():
        raw = records[k + ("trades",)]
        if (
            raw["status"] == "ok"
            and not total(raw, "invalid pre post reverse duplicates reverse_id")
            and num(r, "trades_valid") == 1440
            and num(r, "trades_active") > 0
            and not total(r, "trades_unmatched trades_mismatch")
        ):
            additional.add(k)
            row = extra[k]
            require(row["previous"] == r["chosen"] and row["source"] == "trades", k)
            near(total(row, "original new") - val(row, "lost"), row["replacement"], k)
            if k in applied:
                near(row["original"], applied[k]["replacement"], k)
    require(set(extra) == additional and len(extra) == 40, "minute-matched raw data")
    daily(
        "repair_daily",
        {k + (None,): value for k, value in data.items()},
        "symbol period rule variant",
        None,
        lambda r: True,
    )
    for k, r in data.items():
        ref = data[k[:-1] + ("original",)]
        pnl(r)
        near(val(r, "final") - val(ref, "final"), r["nav_delta"], k)
        near(val(r, "trades") - val(ref, "trades"), r["trades_delta"], k)
        near(r["over4h"], r["over_4h_time"], k)
        if k[-1] == "both" and k[-2] not in ("VALUE", "VW_FADE", "VW_TREND"):
            sec = data[k[:-1] + ("seconds",)]
            near(r["final"], sec["final"], k)
            require(r["movement_hash"] == sec["movement_hash"], k)
        for c in ("nav_error", "cash_error", "inventory_error", "funding_error"):
            near(r[c], 0, k)


def pivot_check():
    whole = {}
    for c in ("btc", "eth"):
        for suffix in ("", "_extra"):
            for r in rows(c + suffix + "_performance"):
                if r["period"] == "whole" and r["scenario"] == "standard":
                    whole[c.upper(), r["rule"]] = r
    u = unique("uncertainty_whole", "asset rule block")
    require(len(u) == 116, "whole family")
    for (a, rule, block), r in u.items():
        w = whole[a, rule]
        require(block in ("30", "90") and num(r, "family_size") == 58, r)
        require(num(r, "n_days") == 2160 and num(r, "replications") == 5000, r)
        near(w["trades"], r["trades"], rule)
        near(w["cagr"], r["estimate"], rule)
        require(val(r, "p_individual") <= val(r, "p_joint") <= 1, rule)
    attr = unique("pivot_attribution", "asset span entry_period side")
    for k, r in attr.items():
        amt = val(r, "gross") + val(r, "received") - total(r, "cost fee paid")
        near(amt, r["net"], k)
        if k[3] == "both":
            for col in ("trades", "net", "gross", "fee", "cost", "turnover"):
                near(
                    r[col],
                    sum(
                        float(attr[k[:3] + (s,)][col])
                        for s in ("long", "short")
                        if k[:3] + (s,) in attr
                    ),
                    k,
                )
    for a in ("ETH", "BTC"):
        w = whole[a, "PIVOT_VW"]
        x = attr[a, "all", "whole", "both"]
        near(val(w, "final") - 1000, x["net"], a)
        near(w["outside_top5"], x["ex5"], a)
        for span in ("year", "month"):
            groups = [
                v for k, v in attr.items() if k[:2] == (a, span) and k[3] == "both"
            ]
            for col in ("trades", "gross", "fee", "turnover", "cost", "net"):
                near(x[col], math.fsum(val(v, col) for v in groups), a)
            near(val(x, "net") - max(val(v, "net") for v in groups), x["ex_" + span], a)
    if not include("pivot_transfer"):
        return
    events = defaultdict(list)
    for r in rows("pivot_events"):
        k = key(r, "asset venue origin hold")
        m = num(r, "minute")
        require(0 <= m < 1062 * 1440 and m % 15 == 0 and num(r, "side") in (-1, 1), k)
        if r["origin"] == "native":
            require(num(r, "local") == 1 and num(r, "opposite") == 0, k)
        if r["net"]:
            near(
                val(r, "gross") - total(r, "impact fee") + val(r, "funding"),
                r["net"],
                k,
            )
        if r["week"] and r["net"]:
            near(val(r, "net") - val(r, "week"), r["difference"], k)
        else:
            require(not r["difference"], k)
        events[k].append(r)
    panel = unique("pivot_transfer", "asset venue origin hold era block")
    require(len(events) == 20 and len(panel) == 120, "transfer grid")
    for k, g in events.items():
        if k[2] == "binance":
            src = events[k[0], "USDT", "native", k[3]]
            require(
                [key(t, "minute side") for t in g]
                == [key(t, "minute side") for t in src],
                k,
            )
        for phase in ("all", "2024", "late"):
            h = [
                t
                for t in g
                if phase == "all"
                or ((num(t, "minute") < 363 * 1440) == (phase == "2024"))
            ]
            for block in ("30", "90"):
                row = panel[k + (phase, block)]
                near(row["events"], len(h), k)
                near(row["local"], sum(num(t, "local") for t in h), k)
                for f, count in (("net", "valid"), ("difference", "pairs")):
                    ok = [val(t, f) for t in h if t[f]]
                    near(len(ok), row[count], k)
                    near(row[f], math.fsum(ok) / len(ok), k)
    COUNT["pivot_events"] = sum(map(len, events.values()))


def index_crosscheck():
    data = unique("strategy_index", "asset rule")
    require(len(data) == 58, "strategy index")
    links = set()
    for r in rows("references", "sources"):
        links.update([r["link"], r["inspected_via"]])
    for c in ("btc", "eth"):
        for stem in ("_", "_extra_"):
            perf = unique(c + stem + "performance", "rule period scenario")
            for (name, period, scenario), r in perf.items():
                if (
                    period != "late"
                    or scenario != "standard"
                    or name in {"HOLD", "CLOCK", "EMA20_4H", "ICHI_LONG", "EMA3_LONG"}
                ):
                    continue
                k = (c.upper(), name)
                a = data[k]
                require(
                    a["link"] in links and (not a["related"] or a["related"] in links),
                    k,
                )
                for col in (
                    "trades",
                    "total",
                    "stress",
                    "turnover",
                    "cagr",
                    "fee",
                    "execution",
                ):
                    near(a["late_" + col], r[col], k)
                near(a["late_ex5"], r["outside_top5"], k)
                near(a["late_net_funding"], val(r, "received") - val(r, "paid"), k)
                near(a["late_no_friction"], perf[name, "late", "gross"]["total"], k)
                for col in ("total", "cagr"):
                    near(a["whole_" + col], perf[name, "whole", "standard"][col], k)
                pub = perf.get((name, "published", "standard"))
                if pub:
                    require(a["pub_start"] == pub["start"], k)
                    for col in ("days", "total", "trades"):
                        near(a["pub_" + col], pub[col], k)
                else:
                    require(
                        not any(
                            a["pub_" + col]
                            for col in ("start", "days", "total", "trades")
                        ),
                        k,
                    )
                COUNT["indexed"] += 1
    require(COUNT["indexed"] == 58, "rule names")


def byforce_check(mode):
    label = "byforce_" + mode
    history = mode == "history"
    providers = {"Binance", "Bybit"}
    if history:
        arc = unique("byforce_archives", "day", "sources")
        require(
            len(arc) == 21 and sum(num(v, "records") for v in arc.values()) == 568563,
            label,
        )
        for k, r in arc.items():
            d = date.fromisoformat(k[0])
            require(
                date(2025, 3, 1) <= d <= date(2026, 11, 1)
                and d.day == 1
                and num(r, "bytes") > 0,
                k,
            )
            require(
                re.fullmatch(r"[a-f0-9]{64}", r["digest"])
                and total(r, "invalid outside") == 0,
                k,
            )
        main = unique("snapshot_history_days", "day symbol depth rule delay")
    else:
        captures = list(rows("byforce_capture", "sources"))
        require(captures and sum(num(r, "received") for r in captures) > 0, label)
        for r in captures:
            for field in ("health", "stream"):
                require(re.fullmatch(r"[a-f0-9]{64}", r[field]), label)
            near(r["duration_ms"], 14400000, label)
        time = unique(label + "_latency", "provider symbol")
        require(len(time) == 22, label)
    coverage = unique(label + "_coverage", "provider day symbol")
    n = 210 if history else 22
    require(len(coverage) == n, label)
    for k, r in coverage.items():
        require(k[0] in providers and num(r, "observed") >= num(r, "large"), k)
        near(r["large"], total(r, "clusters quiet_or_warm"), k)
        near(r["clusters"], total(r, "signals boundary small"), k)
        if not history:
            near(r["observed"], time[k[0], k[2]]["observed"], k)
    cols = "asset depth rule delay"
    days = unique(label + "_days", "provider day symbol depth rule delay")
    g = defaultdict(list)
    require(len(days) == n * 20, label)
    for k, r in days.items():
        near(r["signals"], coverage[k[:3]]["signals"], k)
        near(
            r["signals"],
            total(
                r,
                "boundary_rejected stale_entry thin_entry stale_exit thin_exit paired",
            ),
            k,
        )
        near(val(r, "sum_net"), val(r, "sum_gross") - val(r, "sum_fee"), k)
        near(val(r, "sum_stress"), val(r, "sum_net") - val(r, "sum_fee") / 5, k)
        require(num(r, "paired") >= max(num(r, "common"), num(r, "wins")), k)
        if history and k[0] == "Binance":
            a = main[k[1:]]
            for f in ("signals", "paired", "sum_net", "sum_mid", "sum_ms"):
                near(r[f], a[f], k)
        g[key(r, "provider " + cols)].append(r)
    sums = unique(label, "provider " + cols)
    delta = unique(label + "_difference", cols)
    require(set(sums) == set(g) and len(sums) == 2 * len(delta) == 120, label)
    for k, r in sums.items():
        for f in (
            "signals",
            "paired",
            "sum_net",
            "sum_mid",
            "sum_gross",
            "common",
            "sum_delta",
        ):
            near(r[f], math.fsum(val(z, f) for z in g[k]), k)
        q = delta[k[1:]]
        count = num(r, "paired")
        near(count, q[k[0].lower()], k)
        if count:
            near(r["net"], val(r, "sum_net") / count, k)
            near(r["net"], q[k[0].lower() + "_net"], k)
        else:
            require(not r["net"], k)
        if num(q, "bybit") and num(q, "binance"):
            near(q["difference"], val(q, "bybit_net") - val(q, "binance_net"), k)
        else:
            require(not q["difference"], k)
    COUNT["byforce_rows"] += len(days)


def receipt_check():
    raw = unique("maker_flows", "day symbol", "sources")
    rec = unique("arrivals", "day symbol", "sources")
    require(len(raw) == 355 and len(rec) in (327, 355), "historical clock sample")
    cutoff = max(k[0] for k, r in rec.items() if r["provider"] == "td")
    expected = {k for k, q in raw.items() if q["provider"] == "rank" or k[0] <= cutoff}
    require(expected == set(rec), "historical clocks, inclusive major cutoff")
    common_days = len({k[0] for k in expected if k[0] <= cutoff})
    require(common_days in (57, 71), "historical clock balanced days")
    for k, r in rec.items():
        for f in ("sha256", "snapshot", "records", "outside", "reversed", "invalid"):
            require(r[f] == raw[k][f], (k, f))
        require(num(r, "records") >= num(r, "negative") >= num(r, "pre100") >= 0, k)
        require(num(r, "records") >= num(r, "over500") >= num(r, "over2000") >= 0, k)
        for f in ("scanner", "arrivals"):
            require(re.fullmatch(r"[a-f0-9]{64}", r[f]), k)
    patches = unique("arrival_patch", "tag symbol", "sources")
    require(
        set(patches) == {("2022-04-01", s) for s in ("FTMUSDT", "ONEUSDT")},
        "kline overrides",
    )
    for k, r in patches.items():
        require(num(r, "valid") == 1440 and num(r, "bytes") > 0, k)
        require(re.fullmatch(r"[a-f0-9]{64}", r["monthly_hash"]), k)
    checks = unique("arrival_bars", "day symbol ms")
    combined = unique("arrival_accuracy", "group ms")
    require(len(checks) == len(rec) * 9 and len(combined) == 54, "received bars")
    sums = {}
    for k, r in checks.items():
        require(k[:2] in rec and re.fullmatch(r"[a-f0-9]{64}", r["kline"]), k)
        if k[:2] in patches:
            require(
                r["kline"] == patches[k[:2]]["sha256"] and num(r, "known") == 1439, k
            )
        require(
            1439
            >= num(r, "known")
            >= num(r, "official")
            >= num(r, "available")
            >= num(r, "exact8")
            >= num(r, "exact9"),
            k,
        )
        for s in ("flow", "trend"):
            near(
                r[s + "_target"],
                sum(num(r, s + "_" + q) for q in ("matched", "missed", "opposite")),
                k,
            )
        for g in (
            (r["group"], "alts") if r["group"].startswith("rank_") else (r["group"],)
        ):
            key = (g, r["ms"])
            sums.setdefault(key, Counter()).update(
                {n: num(r, n) for n in combined[key] if n not in ("ms", "group")}
            )
    require(sums.keys() == combined.keys(), "received groups")
    for k, r in sums.items():
        for field, n in r.items():
            near(n, combined[k][field], k)
    tags = "rule clock ms"
    orders = unique("arrival_orders", "day symbol " + tags)
    pooled = unique("arrival_paired", "group " + tags)
    require(len(orders) == len(rec) * 24 and len(pooled) == 144, "received event count")
    for k, r in orders.items():
        require(
            k[:2] in rec
            and 1422
            >= num(r, "signals")
            >= num(r, "ready")
            >= num(r, "entered")
            >= num(r, "paired"),
            k,
        )
        near(r["net"], total(r, "price funding") - val(r, "fee"), k)
        for comparator, peer in (
            ("two", k[:-1] + ("2000",)),
            ("official", k[:-2] + ("official", k[-1])),
        ):
            other = orders[peer]
            both = num(r, comparator + "_same") + num(r, comparator + "_opposite")
            near(other["paired"], both + num(r, comparator + "_lost"), k)
            near(r["paired"], both + num(r, comparator + "_added"), k)
            near(r[comparator + "_gap"], val(r, "net") - val(other, "net"), k)
    common = unique("arrival_balanced", "group " + tags)
    check_accuracy = unique("arrival_balanced_accuracy", "group ms")
    require(
        common.keys() == pooled.keys() and combined.keys() == check_accuracy.keys(),
        "common clocks",
    )
    ref = defaultdict(Counter)
    details = defaultdict(Counter)
    for k, r in checks.items():
        if k[0] > cutoff:
            continue
        for g in (
            (r["group"], "alts") if r["group"].startswith("rank_") else (r["group"],)
        ):
            y = g, r["ms"]
            ref[y].update(
                {s: num(r, s) for s in combined[y] if s not in ("ms", "group")}
            )
    for k, r in ref.items():
        for f, value in r.items():
            near(value, check_accuracy[k][f], k)
    for k, r in orders.items():
        for g in (
            (r["group"], "alts") if r["group"].startswith("rank_") else (r["group"],)
        ):
            for paired_only in (False, True):
                if paired_only and k[0] > cutoff:
                    continue
                q = (g,) + k[2:] + (paired_only,)
                details[q].update(
                    {
                        s: val(r, s)
                        for s in (
                            "signals",
                            "paired",
                            "net",
                            "funding",
                            "fee",
                            "two_same",
                            "two_difference",
                            "official_gap",
                        )
                    }
                )
    for is_common, table in ((False, pooled), (True, common)):
        for k, r in table.items():
            n = common_days if is_common or k[0] in ("BTC", "ETH") else 71
            require(num(r, "days") == n and num(r, "paired") > 0, k)
            for f, m in details[k + (is_common,)].items():
                near(m, r[f], k, 0.0001)
            near(val(r, "net") / val(r, "paired"), r["net_bp"], k)
            near(r["net"], total(r, "price funding") - val(r, "fee"), k, 0.0001)
            if num(r, "two_same"):
                near(
                    val(r, "two_difference") / val(r, "two_same"), r["same_diff_bp"], k
                )
            if r["clock"] == "official":
                near(r["official_gap"], 0, k)
    COUNT["receipt_days"] += len(rec)


def candidate_check():
    a = list(rows("candidate_archives", "sources"))
    require(len(a) == 111, "candidate files")
    require(
        Counter(r["kind"] for r in a)
        == Counter(m1=27, mark1=27, trades=27, aggTrades=27, funding_api=1, spot=2),
        "candidate coverage",
    )
    for r in a:
        require(
            re.fullmatch(r"[a-f0-9]{64}", r["sha256"]) and num(r, "bytes") > 0, r["tag"]
        )
    p = unique("candidate_precision", "day")
    require(
        len(p) == 27 and min(p) == ("2026-12-01",) and max(p) == ("2026-12-27",),
        "candidate dates",
    )
    for k, r in p.items():
        near(total(r, "raw_valid missing"), 1440, k)
        require(0 <= num(r, "raw_diff") <= num(r, "raw_active") <= 1440, k)
    fund = unique("candidate_funding", "sec")
    require(
        {int(x[0]) for x in fund} == set(range(0, 27 * 86400, 28800)), "candidate rates"
    )
    data = account("candidate", "symbol rule", count=12, only=lambda r: True)
    normalized = {}
    modes = "signed_second signed_ms posted active gross fees_2_5".split()
    for k, r in data.items():
        symbol, rule, mode = k
        require(
            symbol == "ETHUSDC" and rule in ("PIVOT_VW", "VW_TREND") and mode in modes,
            k,
        )
        require(
            r["start"] == "2026-12-01" and r["stop"] == "2026-12-28" and not r["cagr"],
            k,
        )
        near(
            r["converted"], val(r, "final") * val(r, "fx_close") / val(r, "fx_open"), k
        )
        near(r["converted_11"], val(r, "converted") * 0.9989 / 1.0011, k)
        near(r["without_best"], val(r, "final") - 1000 - val(r, "best_trade"), k)
        if mode in ("active", "gross"):
            fee = val(r, "turnover") * (0.0004 if mode == "active" else 0)
        else:
            taker = val(r, "turnover") - val(r, "passive_turnover")
            fee = (
                0.0004 * taker
                if mode != "fees_2_5"
                else 0.0005 * taker + 0.0002 * val(r, "passive_turnover")
            )
            require(num(r, "submitted") >= num(r, "rested") >= num(r, "trades"), k)
        near(r["fee"], fee, k)
        normalized[k + ("held", "standard")] = r
    positions("candidate", normalized, "symbol rule scenario", "held")


def through_check():
    archives = list(rows("through_archives", "sources"))
    require(
        len(archives) == 20 and sum(num(x, "minutes") for x in archives) == 609 * 1440,
        "raw months",
    )
    for x in archives:
        require(x["symbol"] == "ETHUSDC" and num(x, "rows") > 0, x["month"])
        require(
            all(
                re.fullmatch(r"[a-f0-9]{64}", x[k])
                for k in ("digest", "sha256", "scanner")
            ),
            x["month"],
        )
        require(num(x, "rpi_field") or not num(x, "excluded_rpi"), x["month"])
    cols = "symbol rule period"
    data = account(
        "through",
        cols,
        count=232,
        only=lambda r: r["scenario"] in ("posted", "signed_second"),
    )
    matches = unique("through_matches", cols)
    require(len(matches) == 58, "ETHUSDC matches")
    for k, r in matches.items():
        w = data[k + ("posted",)]
        near(r["trades"], w["trades"], k)
        near(r["trades"], total(r, "earlier same later no_signed"), k)
        require(
            0
            <= num(r, "same_full_ms")
            <= num(r, "same_full")
            <= num(r, "same_any")
            <= num(r, "same"),
            k,
        )
        require(0 <= num(r, "same_supported_lots") <= num(r, "original_lots"), k)
    for k, r in data.items():
        near(r["submitted"], total(r, "last_stale post_cross rested"), k)
        near(r["rested"], total(r, "expired first_penetration"), k)
        near(r["first_penetration"], total(r, "trades no_capacity"), k)
        require(k[-1] in ("posted", "signed_second", "signed_ms", "all_printed"), k)
    if include("post_performance"):
        originals = unique("post_accounting", cols + " scenario")
        for r in rows("through_accounting"):
            if r["scenario"] == "posted":
                k = key(r, cols + " scenario")
                require(r["movement_hash"] == originals[k]["movement_hash"], k)


def intersections():
    for label, cols, size in (
        ("through", "symbol rule period scenario", 232),
        ("candidate", "symbol rule scenario", 8),
    ):
        if not include(label + "_intersection"):
            continue
        data = unique(label + "_performance", cols)
        rows_ = unique(label + "_intersection", cols)
        require(len(rows_) == size, label)
        for k, r in rows_.items():
            m = data[k]
            near(r["submitted"], m["submitted"], k)
            near(r["trades"], m["trades"], k)
            near(r["net"], val(m, "final") - 1000, k)
            require(
                num(r, "sent_bad") >= num(r, "accepted_bad") >= num(r, "entry_bad"), k
            )
            near(r["accepted_bad"], total(r, "entry_bad no_size_bad expired_bad"), k)
            require(
                num(r, "trades")
                >= num(r, "day_bad")
                >= num(r, "overlap_bad")
                >= max(num(r, "entry_bad"), num(r, "exit_bad")),
                k,
            )
            require(
                val(r, "discount_day")
                <= val(r, "discount_minute") + 1.0e-7
                <= val(r, "net") + 2.0e-7,
                k,
            )
        anomalies = list(rows(label + "_anomalies"))
        if label == "candidate":
            ref = list(rows("candidate_precision"))
            near(
                len(anomalies),
                sum(total(r, "raw_diff raw_activity missing") for r in ref),
                label,
            )
        else:
            ref = list(rows("through_archives", "sources"))
            near(
                len(anomalies),
                sum(
                    total(r, "diff_bars inconsistent_activity minutes")
                    - val(r, "valid")
                    for r in ref
                ),
                label,
            )


def pressure_check():
    fields = "asset venue source rule period"
    data = account("pressure", fields, count=504)
    audits = unique("pressure_accounting", fields + " scenario")
    prior = {}
    for asset in ("btc", "eth"):
        prior.update(
            unique(
                "cascade_" + asset + "_accounting",
                "asset source rule hold period scenario",
            )
        )
    thresholds = unique("pressure_thresholds", "asset day")
    require(
        len(thresholds) == 974
        and min(val(r, "threshold") for r in thresholds.values()) > 0,
        "taker thresholds",
    )
    latest = {}
    for r in rows("pressure_events"):
        k = key(r, "asset source")
        require(
            num(r, "reversal") in (-1, 1) and num(r, "minute") > latest.get(k, 0) + 60,
            k,
        )
        latest[k] = num(r, "minute")
    require(len(latest) == 6, "pressure sources")
    for k, r in data.items():
        asset, venue, src, rule, period, mode = k
        if r["status"] != "closed":
            require(venue == "Bitfinex", k)
            continue
        if venue == "USDT" and src != "flow":
            orig = prior[asset, src, rule, "60", period, mode]
            require(audits[k]["global_hash"] == orig["movement_hash"], k)
            for x in ("settlements", "trades", "fills"):
                near(audits[k][x], orig[x], k)
        months = {"whole": 16, "y25": 5, "y26": 11}[period]
        near(val(r, "surplus_month") * months, val(r, "final") - 1000, k)
        require(num(r, "events") >= num(r, "signals") >= num(r, "trades"), k)
        if venue == "Bitfinex" or mode == "gross":
            near(r["fee"], 0, k)
        elif venue == "USDT":
            near(r["fee"], val(r, "turnover") * 0.0005, k)
        elif period == "y26":
            near(r["fee"], val(r, "turnover") * 0.0004, k)
    panel = unique("pressure_uncertainty", "asset venue source rule block")
    expected = {
        k[:4] + (block,)
        for k, r in data.items()
        if k[-2:] == ("y26", "standard") and r["status"] == "closed"
        for block in ("30", "90")
    }
    require(set(panel) == expected, "pressure inference")
    for k, r in panel.items():
        near(r["estimate"], data[k[:-1] + ("y26", "standard")]["total"], k)


def clock_check():
    import calendar

    info = unique("clock_sources", "symbol tag", "sources")
    fits = unique("clock_fits", "asset month")
    short = unique("clock_short", "asset period")
    minutes = unique("clock_prices", "asset period delay")
    quotes = unique("clock_book", "asset day delay")
    require(
        (len(info), len(fits), len(short), len(minutes), len(quotes))
        == (62, 50, 54, 216, 200),
        "clock calendar",
    )
    for k, z in info.items():
        m = date.fromisoformat(k[1] + "-01")
        days = calendar.monthrange(m.year, m.month)[1]
        near(z["days"], days, k)
        near(z["windows"], 96 * days, k)
        for f in ("parser", "tape", "sha256"):
            require(re.fullmatch(r"[a-f0-9]{64}", z[f]), k)
    for k, r in fits.items():
        month = date.fromisoformat(k[1] + "-01")
        begin = date.fromisoformat(r["first_train"])
        require(
            begin.day == 1
            and 12 * (month.year - begin.year) + month.month - begin.month == 6,
            k,
        )
        near(r["train"], (month - begin).days * 96, k)
        near(r["test"], calendar.monthrange(month.year, month.month)[1] * 96, k)
        t = short[k]
        require(
            num(t, "boundaries")
            == num(r, "test")
            >= num(r, "forecasts")
            >= num(t, "observations"),
            k,
        )
        require(
            num(r, "train") >= num(r, "train_r")
            and num(r, "train") >= num(r, "train_f")
            and 0 <= num(r, "variables") <= 40
            and (num(r, "variables") == 0) == (t["slope"] == "")
            and val(r, "max_gap") <= 1.00001e-6,
            k,
        )
    for a in ("BTC", "ETH"):
        normal = short[a, "whole"]
        items = [short[k] for k in fits if k[0] == a]
        near(
            normal["gross_bp"],
            math.fsum(val(z, "gross_bp") * num(z, "observations") for z in items)
            / num(normal, "observations"),
            a,
        )
        near(normal["boundaries"], (date(2026, 12, 1) - date(2024, 11, 1)).days * 96, a)
        near(normal["observations"], sum(num(z, "observations") for z in items), a)
    for k, r in minutes.items():
        v = val(r, "turnover")
        require(
            v > 0 and num(r, "eligible") >= num(r, "filled") >= num(r, "partial"), k
        )
        near(r["net_usdt"], val(r, "gross_usdt") * (1 + 5.0e-8) - v * 0.0006, k)
        near(r["break_even_per_side_bp"], val(r, "gross_usdt") * 10000 / v, k)
        near(r["net_per_side_bp"], val(r, "net_usdt") * 10000 / v, k)
    for k, r in quotes.items():
        require(96 >= num(r, "matched") >= num(r, "common"), k)
        if num(r, "matched"):
            near(val(r, "executable_bp") - 10, r["net_after_5bp"], k)
    paths = unique("clock_performance", "asset rule period scenario")
    require(len(paths) == 184, "clock accounts")
    for k, r in paths.items():
        require(num(r, "delay") >= (60 if k[1] == "FLOW60" else 10), k)
        near(r["fee"], val(r, "turnover") * val(r, "commission_bp") / 10000, k)
    head = unique("clock_uncertainty", "asset rule block")
    require(len(head) == 24, "clock inference")
    for k, r in head.items():
        near(r["estimate"], paths[k[0], k[1], "whole", "standard"]["cagr"], k)
    COUNT["clock_fits"] += len(fits)


def pressure_december():
    x = account("pressure_dec", "symbol", only=lambda r: True, count=12)
    dates = unique("pressure_dec_coverage", "date group")
    require(len(dates) == 57, "partial month coverage")
    for k, r in dates.items():
        near(r["row"], total(r, "market backstop"), k)
        near(0, total(r, "duplicate inconsistent overfill"), k)
    events = {num(t, "minute"): num(t, "side") for t in rows("pressure_dec_events")}
    require(
        len(events) == 24 and min(events) >= 61 and max(events) < 1440 * 19, "december"
    )
    require(all(b - a > 60 for a, b in zip(events, list(events)[1:])), "cooldown")
    trades = defaultdict(list)
    for t in rows("pressure_dec_trades"):
        k = key(t, "symbol scenario")
        trades[k].append(t)
        j = num(t, "minute")
        delay = {"wait2": 2, "wait120": 120}.get(k[1], 10)
        near(t["side"], events[j], k)
        near(t["entry"], 60 * j + delay, k)
        near(total(t, "after cost paid fee"), total(t, "before gross received"), k)
        require(num(t, "exit") >= num(t, "entry"), k)
        cost = 0 if k[1] == "gross" else {"ETHUSDC": 4, "ETHUSDT": 5}[k[0]]
        near(val(t, "fee"), val(t, "turnover") * cost / 10000, k)
    for k, r in x.items():
        t = trades[k]
        require(len(t) == num(r, "trades") == len(events), k)
        near(t[0]["before"], 1000, k)
        for left, right in zip(t, t[1:]):
            near(left["after"], right["before"], k)
        near(t[-1]["after"], r["final"], k)
        net = sorted((val(z, "after") - val(z, "before") for z in t), reverse=True)
        for n in (1, 5):
            near(sum(net[n:]), r[f"outside_top{n}"], k)


def target_check():
    cols = "symbol rule budget period"
    p = unique("stake_performance", cols + " scenario")
    x = unique("target_bounds", cols + " block")
    require(len(x) == 696, "target curves")
    for k, r in x.items():
        a = p[k[:-1] + ("standard",)]
        require(k[-1] in ("30", "90", "180") and num(r, "reps") == 5000, k)
        near(r["annual"], a["cagr"], k)
        near(r["days"], a["days"], k)
        near(r["family"], 116, k)
        near(
            r["joint_upper"],
            math.expm1(
                math.log1p(val(a, "cagr")) + val(r, "log_sd") * val(r, "critical95")
            ),
            k,
        )
        for f in ("need0", "need50", "need100", "annual_turnover"):
            near(r[f], x[k[:-1] + ("30",)][f], k)
        require(val(r, "need0") < val(r, "need50") < val(r, "need100"), k)
    last = {}
    rates = defaultdict(list)
    for r in rows("stake_daily"):
        k = key(r, cols)
        ref = x[k + ("30",)]
        i = 2160 - num(ref, "days") + len(rates[k])
        near(r["day"], i, k)
        prev = last.get(k, 1000.0)
        last[k] = val(r, "nav")
        rates[k].append((last[k] / prev, val(r, "turnover") / prev))
    require(len(rates) == 232, "target scenarios")
    for k, z in rates.items():
        r = x[k + ("30",)]
        near(r["days"], len(z), k)
        near(r["annual_turnover"], math.fsum(t for _, t in z) * 365 / len(z), k)
        for target in (0, 50, 100):
            b = val(r, f"need{target}") / 10000
            factor = math.fsum(math.log(y + t * b) for y, t in z) * 365 / len(z)
            near(factor, math.log1p(target / 100), k, tol=2e-8)
    COUNT["economic_bounds"] += len(x)


def bybit_days():
    files = unique("bybit_trades", "asset day", "sources")
    tape = unique("orb_bybit_precision", "asset day")
    windows = unique("orb_boundaries", "asset day")
    require(
        files.keys() == tape.keys() == windows.keys() and len(tape) == 794, "tape dates"
    )
    require(Counter(k[0] for k in files) == Counter(BTC=418, ETH=376), "positive days")
    totals = Counter()
    for k, r in tape.items():
        w = windows[k]
        f = files[k]
        for j in ("sha256", "digest", "parser"):
            require(re.fullmatch(r"[a-f0-9]{64}", f[j]), k)
        require(num(f, "rows") >= num(f, "occupied") > 0 and num(f, "bytes") > 0, k)
        require(num(f, "rpi") <= num(f, "rows") and num(f, "reverse") == 0, k)
        near(w["minutes"], 1440, k)
        near(r["both"], 1440, k)
        near(w["first"], 1440 - num(r, "open"), k)
        near(w["minutes"], total(w, "first previous neither") - num(w, "both"), k)
        for a in ("inclusive_high", "inclusive_low", "inclusive_close", "previous"):
            near(w[a], 1440, k)
        near(w["v5"], total(w, "common v5_only"), k)
        near(w["actual"], total(w, "common actual_only"), k)
        require(num(w, "stop_diff") <= num(w, "common") and num(w, "v5") > 0, k)
        totals[k[0]] += num(w, "v5")
    primary = unique("orb_snapshot", "asset venue period")
    pairs = unique("orb_overlap", "asset period left right")
    require(len(primary) == len(pairs) == 36, "orb summary")
    for k, v in totals.items():
        near(primary[k, "Bybit", "whole"]["signals"], v, k)
    for k, r in pairs.items():
        asset, period, left, right = k
        for side, venue in (("left", left), ("right", right)):
            q = primary[asset, venue, period]
            near(r["signals_" + side], q["signals"], k)
            if period == "whole":
                near(r["fills_" + side], q["trades"], k)
            require(
                num(r, "shared_fill")
                <= num(r, "fills_" + side)
                <= num(r, "signals_" + side),
                k,
            )
        require(
            num(r, "shared_fill") <= num(r, "shared_signal") <= num(r, "union_signal"),
            k,
        )
        near(
            total(r, "shared_signal union_signal"),
            total(r, "signals_left signals_right"),
            k,
        )
        require(-1 <= val(r, "corr") <= 1 and 0 <= val(r, "win_agreement") <= 1, k)
    bands = unique("orb_uncertainty", "asset venue period against block")
    for k, r in bands.items():
        require(val(r, "lower") <= val(r, "upper") and 0 <= val(r, "p_joint") <= 1, k)
        if k[3] == "cash":
            near(r["estimate"], primary[k[:3]]["total"], k)
    COUNT["ny_tape_days"] += len(tape)
    COUNT["ny_calendar_tests"] += len(bands)


def event_concentration():
    fields = "asset rule"
    main = unique("snapshot_field", "asset rule depth delay")
    tail = unique("snapshot_field_tail", fields)
    ev = unique("snapshot_field_events", "asset rule symbol rank_in_time")
    require(len(tail) == 6, "event groups")
    cash = defaultdict(list)
    counts = defaultdict(Counter)
    hours = defaultdict(Counter)
    for (asset, rule, s, i), r in ev.items():
        k = asset, rule
        ref = "continue" if rule == "reverse" else "reverse"
        t = num(r, "entry_second")
        require(
            t == num(ev[asset, ref, s, i], "entry_second")
            and num(r, "hour") == t // 3600 % 24,
            k,
        )
        n = int(i)
        dt = t - num(ev[asset, rule, s, str(n - 1)], "entry_second") if n > 1 else 900
        require(dt >= 0 and num(r, "overlap") == int(dt < 900), k)
        counts[k]["signals"] += 1
        counts[k]["overlap"] += dt < 900
        if num(r, "paired"):
            counts[k]["paired"] += 1
            counts[k]["paired_overlap"] += dt < 900
            z = val(r, "net_bp")
            cash[k].append(z)
            hours[k][num(r, "hour")] += z
        else:
            require(r["net_bp"] == "", k)
    require(set(tail) == set(cash), fields)
    for k, r in tail.items():
        src = main[k + ("0.5", "500")]
        x = sorted(cash[k])
        n = len(x)
        for c in ("paired", "wins", "signals"):
            near(r[c], src[c], k)
        for c in ("paired", "paired_overlap", "signals", "overlap"):
            near(r[c], counts[k][c], k)
        near(r["mean"], src["net"], k)
        near(r["mean"], math.fsum(x) / n, k)
        near(r["median"], (x[(n - 1) // 2] + x[n // 2]) / 2, k)
        near(r["strongest"], x[-1], k)
        near(r["unfavorable"], x[0], k)
        near(r["outside_one"], math.fsum(x[:-1]) / (n - 1), k)
        near(r["outside_five"], math.fsum(x[:-5]) / (n - 5), k)
        near(r["wins"], sum(c > 0 for c in x), k)
        near(r["active_hours"], len(hours[k]), k)
        near(r["positive_hours"], sum(c > 0 for c in hours[k].values()), k)
    COUNT["field_events"] += len(ev)


def snapshot_check(mode):
    label = "snapshot_" + mode
    cover = unique(label + "_coverage", "day symbol")
    n = 355 if mode == "history" else 11
    require(len(cover) == n, label)
    for k, r in cover.items():
        require(num(r, "observed") >= num(r, "large"), k)
        near(r["large"], total(r, "clusters quiet_or_warm"), k)
        near(r["clusters"], total(r, "boundary small signals"), k)
    tags = "asset rule depth delay"
    group = unique(label, tags)
    details = unique(label + "_days", "day symbol " + tags)
    require(len(group) == 60 and len(details) == n * 20, label)
    counts = "boundary_rejected stale_entry thin_entry stale_exit thin_exit paired"
    totals = defaultdict(Counter)
    for k, r in details.items():
        near(r["signals"], cover[k[:2]]["signals"], k)
        near(r["signals"], total(r, counts), k)
        require(
            num(r, "wins") <= num(r, "paired") and num(r, "common") <= num(r, "paired"),
            k,
        )
        near(r["sum_net"], val(r, "sum_gross") - val(r, "sum_fee"), k)
        near(r["sum_stress"], val(r, "sum_net") - val(r, "sum_fee") / 5, k)
        if k[-1] == "500":
            near(r["common"], r["paired"], k)
            near(r["sum_delta"], 0, k)
        for f in r:
            if f not in ("symbol", "day", "slot") and f not in tags.split():
                totals[k[2:]][f] += val(r, f)
    require(totals.keys() == group.keys(), label)
    for k, r in group.items():
        for f, v in totals[k].items():
            near(r[f], v, k, 0.0001)
        for name in "net fee stress gross mid saved delta ms".split():
            denom = (
                "common"
                if name in ("saved", "delta")
                else ("signals" if name == "ms" else "paired")
            )
            if num(r, denom) > 0:
                near(r[name], val(r, "sum_" + name) / num(r, denom), k)
    COUNT["snapshot_days"] += len(cover)


def quote_sources():
    ref = "provider day symbol"
    files = unique("book_archives", ref, "sources")
    days = unique("book_days", ref)
    require(files.keys() == days.keys() and len(days) == 995, "all book files")
    require(
        Counter(k[0] for k in files) == Counter(um=640, td=142, rank=213),
        "book providers",
    )
    for k, r in days.items():
        s = files[k]
        for c in ("sha256", "parser", "derived"):
            require(re.fullmatch(r"[a-f0-9]{64}", s[c]), k)
        require(num(s, "bytes") > 0 and num(s, "messages") == num(r, "messages"), k)
        n = num(r, "observed")
        require(1440 == num(r, "grid") >= n >= num(r, "fresh1") >= 0, k)
        require(
            0 <= num(r, "small50") <= num(r, "small150") <= num(r, "small300") <= n, k
        )
        if n:
            require(
                0 <= val(r, "spread50") <= val(r, "spread95") <= val(r, "spread99"), k
            )
            require(0 <= val(r, "age95_s") <= 5, k)
    overlaps = unique("book_overlap", "day symbol clock_ms")
    require(len(overlaps) == 100, "paired book feeds")
    for k, r in overlaps.items():
        require(("td",) + k[:2] in files and ("um",) + k[:2] in files, k)
        require(num(r, "over1") <= num(r, "price_diff") <= num(r, "both") <= 1440, k)
        require(num(r, "size_diff") <= num(r, "both"), k)
    cols = "signals admitted inside entered both common_entry common proxy"
    costs = unique("legacy_arrival", "group depth max_age delay_ms")
    require(len(costs) == 30, "legacy paired prices")
    primary = {}
    for k, r in costs.items():
        require(
            num(r, "signals")
            >= num(r, "admitted")
            >= num(r, "entered")
            >= num(r, "both")
            >= num(r, "common"),
            k,
        )
        require(num(r, "entered") >= num(r, "common_entry") >= num(r, "common"), k)
        require(
            num(r, "inside") >= num(r, "both") or num(r, "inside") >= num(r, "common"),
            k,
        )
        if int(k[-1]) == 2000 and r["diff_from_2s"]:
            near(r["diff_from_2s"], 0, k)
        if float(k[1]) == 1 and float(k[2]) == 5:
            primary[k[0], k[3]] = r
    for label in ("rules", "periods"):
        totals = defaultdict(Counter)
        for r in rows("legacy_arrival_" + label):
            k = r["group"], r["delay_ms"]
            for f in cols.split():
                totals[k][f] += num(r, f)
            if num(r, "common"):
                totals[k]["pnl"] += val(r, "net_common") * num(r, "common")
        require(totals.keys() == primary.keys(), label)
        for k, r in totals.items():
            for f in cols.split():
                near(r[f], primary[k][f], k)
            if r["common"]:
                near(r["pnl"] / r["common"], primary[k]["net_common"], k)
    for r in rows("legacy_queue"):
        k = key(r, "group rule model")
        require(
            num(r, "attempts") >= num(r, "eligible") >= total(r, "fill rejected"), k
        )
        require(
            num(r, "fill") >= num(r, "full") and num(r, "direct") >= num(r, "paired"), k
        )
    COUNT["book_archives"] += len(files)
    COUNT["book_overlap"] += len(overlaps)


def quote_orders():
    keys = "symbol period population rule"
    matched = unique("paired_orders", keys + " depth max_age")
    for k, r in matched.items():
        near(r["orders"], total(r, "eligible missing"), k)
        require(
            num(r, "eligible")
            >= num(r, "present")
            >= num(r, "entry_observed")
            >= num(r, "complete"),
            k,
        )
        require(num(r, "all_days") >= num(r, "fresh") >= num(r, "complete"), k)
        require(
            num(r, "legs")
            >= num(r, "paired_legs")
            >= total(r, "adverse_legs beneficial_legs"),
            k,
        )
        if num(r, "complete"):
            near(r["paired_quote"], total(r, "paired_base delta"), k)
    posted = unique("paired_queue", keys + " model")
    for k, r in posted.items():
        require(
            num(r, "orders") >= num(r, "eligible") >= total(r, "rejected filled"), k
        )
        require(
            num(r, "filled") >= num(r, "complete")
            and num(r, "direct") >= num(r, "paired"),
            k,
        )
    timing = unique("paired_timing", keys + " minutes delay_ms")
    for k, r in timing.items():
        require(num(r, "orders") >= num(r, "all_entry") >= num(r, "all_pairs"), k)
        require(num(r, "same_day") >= num(r, "all_pairs"), k)
        if int(k[-1]) == 2000 and num(r, "all_pairs"):
            near(r["relative_2s"], 0, k)
            near(r["entry_vs2s"], 0, k)
    for data, fields in (
        (matched, "orders eligible complete paired_legs"),
        (posted, "orders eligible filled paired"),
        (timing, "orders all_entry all_pairs"),
    ):
        totals = defaultdict(Counter)
        for k, r in data.items():
            if k[3] != "ALL":
                row = totals[k[:3] + ("ALL",) + k[4:]]
                for f in fields.split():
                    row[f] += num(r, f)
        for k, r in totals.items():
            for f, v in r.items():
                near(v, data[k][f], k)
    COUNT["paired_groups"] += len(matched) + len(timing) + len(posted)


def grid_quotes():
    cols = "asset venue source rule leg"
    agg = unique("grid_quotes", cols)
    days = unique("grid_quote_days", cols + " day")
    totals = defaultdict(Counter)
    for k, r in days.items():
        near(r["observed"], total(r, "crossed inside at_best behind"), k)
        require(num(r, "orders") >= num(r, "observed") and num(r, "days") == 1, k)
        for (
            f
        ) in "orders observed days crossed inside at_best behind matched_60".split():
            totals[k[:-1]][f] += num(r, f)
    require(totals.keys() == agg.keys() and len(totals) > 0, "grid order prices")
    for k, g in totals.items():
        for f, v in g.items():
            near(agg[k][f], v, k)
    COUNT["grid_quotes"] += len(days)


def macro_check():
    from datetime import datetime, timedelta, timezone
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    records = unique("macro_calendar", "kind day", "sources")
    require(len(records) == 118, "press releases")
    require(Counter(k[0] for k in records) == Counter(CPI=70, FOMC=48), "release types")
    prior = None
    for k, item in sorted(records.items()):
        venue, stamp = k
        local = datetime.fromisoformat(item["utc"]).astimezone(ny)
        require(
            item["local"] == local.isoformat() and stamp == local.date().isoformat(), k
        )
        require(local.strftime("%H:%M") == ("14:00" if venue == "FOMC" else "08:30"), k)
        for tag in ("sha256", "index_sha256"):
            require(re.fullmatch(r"[a-f0-9]{64}", item[tag]), k)
        if venue == "FOMC":
            rates = num(item, "lower_bp"), num(item, "upper_bp")
            require(
                rates[1] - rates[0] == 25
                and item["unchanged"] == (str(prior == rates) if prior else ""),
                k,
            )
            prior = rates
    fields = "asset kind rule clock"
    keys = fields + " hold period"
    signals = unique("macro_signals", fields + " event_date")
    require(len(signals) == 2338, "macro agenda")
    active = defaultdict(set)
    events = Counter()
    for k, r in signals.items():
        asset, kind, rule, clock, day = k
        rec = records[kind, day]
        t = datetime.fromisoformat(rec["local"]).astimezone(ny)
        if clock == "prior":
            t = t - timedelta(days=7)
            require(rule != "FED_PAUSE", k)
        m = int(
            (
                t.astimezone(timezone.utc) - datetime(2021, 1, 1, tzinfo=timezone.utc)
            ).total_seconds()
            // 60
        )
        near(m, r["anchor"], k)
        watch = 15 if kind == "FOMC" else (60 if "HOUR" in rule else 1)
        near(r["watch"], watch, k)
        near(r["minute"], m + (60 if "WAIT" in rule else watch), k)
        side = 0
        if r["open"] and r["close"]:
            px = val(r, "close") - val(r, "open")
            side = int(px > 0) - int(px < 0)
        if rule == "FED_PAUSE":
            side = -int(side == 1 and rec["unchanged"] == "True")
        elif rule == "FED_UP":
            side = -int(side == 1)
        elif rule.endswith("_FADE"):
            side = -side
        near(side, r["side"], k)
        for period in ("whole", "after"):
            if period == "after" and t.date() < (
                date(2023, 6, 15) if kind == "FOMC" else date(2022, 11, 11)
            ):
                continue
            tag = k[:-1] + (period,)
            events[tag] += 1
            if side:
                active[tag].add((num(r, "minute"), side))
    data = account("macro", keys, count=1596)
    for k, r in data.items():
        label = k[:4] + (k[5],)
        near(r["signals"], len(active[label]), k)
        near(r["events"], events[label], k)
    trade = defaultdict(list)
    for r in rows("macro_tickets"):
        k = key(r, keys)
        label = k[:4] + (k[5],)
        minute = num(r, "minute")
        require((minute, num(r, "side")) in active[label], k)
        require(
            num(r, "entry") == minute * 60 + 2
            and num(r, "exit") >= num(r, "entry") + 60 * int(k[4]),
            k,
        )
        trade[k].append(val(r, "after") - val(r, "before"))
    for k, r in data.items():
        if k[-1] == "standard":
            p = sorted(trade[k[:-1]])
            near(r["trades"], len(p), k)
            near(1000 + math.fsum(p), r["final"], k)
            near(math.fsum(p[:-1]), r["outside_best"], k)
            near(math.fsum(p[:-5]), r["outside_top5"], k)
    intervals = unique("macro_bands", "asset kind rule hold period against block")
    require(len(intervals) == 480, "macro resamples")
    for k, r in intervals.items():
        asset, kind, rule, h, p, base, block = k
        require(val(r, "lower") <= val(r, "upper"), k)
        first = data[asset, kind, rule, "release", h, p, "standard"]
        ctrl = 1000
        if base == "prior":
            compare = "FED_UP" if rule == "FED_PAUSE" else rule
            ctrl = val(data[asset, kind, compare, "prior", h, p, "standard"], "final")
        near(val(first, "final") / ctrl - 1, r["estimate"], k)
    COUNT["macro_releases"] += len(records) - 1
    COUNT["macro_tickets"] += sum(map(len, trade.values()))


def rank_daily():
    cols = "rule cohort scope period"
    data = unique("rank_performance", cols + " scenario")
    book = unique("rank_accounting", cols + " scenario")
    require(len(data) == 864 and len(book) == 144, "rank ledgers")
    require(
        book.keys() == {k for k in data if k[-1] == "standard"}, "rank primary paths"
    )
    ranked = defaultdict(list)
    for r in rows("rank_orders"):
        k = key(r, cols + " scenario")
        require(k in book and num(r, "end") >= num(r, "start"), k)
        ranked[k].append(val(r, "net"))
    for k, r in data.items():
        signed_assets(r)
        if k[2] == "all":
            near(
                r["intended"],
                sum(
                    num(data[k[:2] + (scope,) + k[3:]], "intended")
                    for scope in ("first", "rest")
                ),
                k,
            )
        if k[3] == "whole":
            near(
                r["intended"],
                sum(
                    num(data[k[:3] + (p, k[4])], "intended")
                    for p in ("early", "validation", "late")
                ),
                k,
            )
        if k[-1] == "standard":
            pk = book[k]
            near(pk["nav_diff"], 0, k)
            near(pk["stress_diff"], 0, k)
            orders = sorted(ranked[k])
            near(len(orders), r["entries"], k)
            near(math.fsum(orders) + 1000, r["final"], k)
            near(math.fsum(orders[:-5]), r["outside_top5"], k)
            near(math.fsum(orders[:-1]), r["outside_top1"], k)
    daily("rank_daily", data, cols, "standard", lambda r: r["scenario"] == "standard")
    COUNT["rank_orders"] += sum(map(len, ranked.values()))
    if include("rank_triplets"):
        from itertools import combinations

        choices = unique("rank_triplets", "rank1 rank2 rank3")
        require(
            set(choices) == {tuple(map(str, x)) for x in combinations(range(3, 37), 3)},
            "full combinations",
        )
        base = choices["6", "18", "36"]
        near(
            base["final"],
            data["BASIS", "sample", "all", "whole", "standard"]["final"],
            "book peer",
        )
        for k, r in choices.items():
            near(r["whole"], val(r, "final") / 1000 - 1, k)
            near(val(r, "final"), 1000 * (1 + val(r, "pre")) * (1 + val(r, "later")), k)
            require((r["source"] == "True") == (r is base), k)
        for q in rows("rank_distribution"):
            near(q["groups"], total(q, "below at above"), "rank percentiles")
            field = q["window"]
            near(q["benchmark"], base[field], field)
            if q["portfolios"] == "all":
                near(q["groups"], len(choices), field)
                near(
                    q["positive"],
                    sum(val(r, field) > 0 for r in choices.values()),
                    field,
                )
        bounds = unique("rank_bands", "rule cohort period block")
        require(len(bounds) == 96, "rank interval count")
        for (rule, group, p, b), r in bounds.items():
            near(
                r["estimate"],
                val(data[rule, group, "all", p, "standard"], "final") / 1000 - 1,
                rule,
            )
        COUNT["rank_sensitivity"] += len(choices)


def rank_seconds():
    """Rebuild the second-level account without market data or numerical packages."""
    src = {}
    for label in ("rank_seconds", "rank_prints"):
        px = unique(label, "identity date", "sources")
        require(len(px) == 617, label)
        for k, r in px.items():
            require(
                r["status"] == "ok" and re.fullmatch("[0-9a-f]{64}", r["sha256"]), k
            )
            require(
                num(r, "rows") > 0
                and num(r, "bytes") > 0
                and total(r, "dupes reverse id_back") == 0
                and r["symbol"] == k[0].rstrip("@") + "USDT",
                k,
            )
            n = num(r, "seconds")
            require(n == src.setdefault(k, n), k)
        require(len(src) == len(px), label)
    seen = set()
    for r in rows("rank_second_seconds"):
        k = (
            r["symbol"],
            date.fromordinal(date(2021, 1, 1).toordinal() + num(r, "day")).isoformat(),
        )
        require(
            k not in seen
            and num(r, "seconds")
            == src[k]
            == total(r, "both aggregate_only raw_only neither"),
            k,
        )
        require(0 <= num(r, "above_1bp") <= num(r, "different") <= num(r, "both"), k)
        seen.add(k)
    require(seen == src.keys(), "rank coverage")
    names = "feed lag period scenario"
    data = unique("rank_second_performance", names)
    calendars = {
        "whole": (0, 2160),
        "late": (1461, 2160),
        "validation": (1095, 1461),
        "early": (0, 1095),
    }
    feeds = ("raw", "aggregate", "aggressor")
    scenes = ("net", "fee_only", "frictionless", "stress", "adverse")
    delays = ("2", "10", "62", "122", "420")
    require(
        set(data)
        == {
            (f, d, p, s)
            for f in feeds
            for d in delays
            for p in calendars
            for s in scenes
        },
        "rank second accounts",
    )
    gap = defaultdict(list)
    for r in rows("rank_second_unresolved"):
        k = key(r, names)
        require(
            k in data
            and num(r, "residual") > 0
            and num(r, "done") - num(r, "entry") >= 14700,
            k,
        )
        gap[k].append(r)
    for k, r in data.items():
        first, end = calendars[k[2]]
        near(r["days"], end - first, k)
        near(
            r["signals"],
            total(
                r,
                "restricted busy capped no_quote no_grid too_small no_print thin entered",
            ),
            k,
        )
        require(
            0 < num(r, "peak_slots") <= 8
            and 0 <= num(r, "proxies") <= num(r, "settled"),
            k,
        )
        require((num(r, "unresolved") > 0) == (num(r, "max_extra") >= 300), k)
        near(len(gap[k]), r["unresolved"], k)
        near(sum(val(q, "pnl") for q in gap[k]), r["unresolved_pnl"], k)
        near(
            sum(num(q, "residual") * val(q, "step") * val(q, "px") for q in gap[k]),
            r["residue_value"],
            k,
        )
        near(r["funding"], total(r, "charges receipts"), k)
        near(
            r["fees"],
            val(r, "turnover") * (0 if k[-1] == "frictionless" else 0.0005),
            k,
        )
        near(r["pnl"], total(r, "gross funding") - total(r, "fees impact"), k)
        near(r["pnl"], total(r, "no_funding_fixed funding"), k)
        near(r["final"], 1000 + val(r, "pnl"), k)
        near(r["break_even_fee"], total(r, "pnl fees") * 1e4 / val(r, "turnover"), k)
        near(r["net_per_side"], val(r, "pnl") * 1e4 / val(r, "turnover"), k)
        near(r["cagr"], (val(r, "final") / 1000) ** (365 / (end - first)) - 1, k)
        require(0 <= val(r, "stress") < 1 and val(r, "peak_ratio") >= 0, k)
    COUNT["paths"] += len(data)
    ordered = rank_ledger("rank_second", data, names, calendars, 0.05, 0.40)
    match = unique("rank_second_matches", "period lag baseline other")
    require(len(match) == 40, "rank pairs")
    for (period, lag, a, b), r in match.items():
        left = ordered[(a, lag, period, "net")]
        right = ordered[(b, lag, period, "net")]
        shared = left.keys() & right.keys()
        near(r["same"], len(shared), period)
        near(r["left"], len(left) - len(shared), period)
        near(r["right"], len(right) - len(shared), period)
        for suffix, orders in [("a", left), ("b", right)]:
            near(
                r["common_" + suffix],
                sum(val(orders[k], "pnl") for k in shared),
                period,
            )
            near(
                r["extra_" + suffix],
                sum(val(orders[k], "pnl") for k in orders.keys() - shared),
                period,
            )


def rank_ledger(label, data, names, calendars, fraction, cap):
    paths = {k for k in data if k[-1] == "net"}
    ordered = defaultdict(dict)
    for q in rows(label + "_orders"):
        k = key(q, names)
        event = num(q, "event")
        require(k in paths and event not in ordered[k] and 0 <= event < 9146, k)
        require(num(q, "rank") in (6, 18, 36) and num(q, "side") in (-1, 1), k)
        t, u = num(q, "entry"), num(q, "done")
        d = num(q, "day")
        start, end = calendars[k[2]]
        require(
            start <= d == t // 86400 <= u // 86400 < end
            and t % 900 == int(k[1])
            and 14400 <= u - t
            and (num(q, "residual") > 0) == (u - t >= 14700),
            (k, event),
        )
        qty, step, request = val(q, "qty"), val(q, "step"), num(q, "requested")
        require(
            0 < num(q, "units") <= request
            and request * step * val(q, "ref") >= val(q, "minimum") - 1e-6
            and request * step <= val(q, "before") * 0.001 + 1e-6
            and request * step * val(q, "ref") <= val(q, "budget") + 1e-6
            and val(q, "budget") <= fraction * val(q, "prior_nav") + 1e-6,
            (k, event),
        )
        near(qty, step * num(q, "units"), k)
        side = num(q, "side")
        near(q["opening"], val(q, "px") * (1 + side * 0.0003), k)
        near(q["closing"], val(q, "out") * (1 - side * 0.0003), k)
        near(q["gross"], (val(q, "out") - val(q, "px")) * side * qty, k)
        near(q["fees"], 0.0005 * qty * total(q, "opening closing"), k)
        near(q["funding"], total(q, "charges receipts"), k)
        near(
            q["pnl"],
            (val(q, "closing") - val(q, "opening")) * side * qty
            + val(q, "funding")
            - val(q, "fees"),
            k,
        )
        ordered[k][event] = q
    require(ordered.keys() == paths, "net orders")
    seen = set()
    for k, g in groupby(rows(label + "_daily"), key=lambda r: key(r, names)):
        require(k in paths and k not in seen, k)
        seen.add(k)
        meta = data[k]
        first, end = calendars[k[2]]
        days = list(g)
        require([num(y, "day") for y in days] == list(range(first, end)), k)
        deals = list(ordered[k].values())
        near(len(deals), meta["entered"], k)
        near(sum(num(q, "residual") > 0 for q in deals), meta["unresolved"], k)
        for t, rows_at_t in groupby(deals, key=lambda q: q["entry"]):
            batch = list(rows_at_t)
            require(
                sum(val(q, "budget") for q in batch)
                <= cap * val(batch[0], "prior_nav") + 1e-5,
                (k, t),
            )
        if label == "rank_budget":
            near(
                sum(
                    num(q, "requested") * val(q, "step") * val(q, "ref") for q in deals
                ),
                meta["request_value"],
                k,
            )
            near(
                sum(val(q, "qty") * val(q, "ref") for q in deals),
                meta["allocation_value"],
                k,
            )
        for col in ("pnl", "fees", "impact", "gross", "funding"):
            near(sum(val(q, col) for q in deals), meta[col], k)
        near(sum(num(q, "settlements") for q in deals), meta["settled"], k)
        near(sum(num(q, "proxies") for q in deals), meta["proxies"], k)
        near(
            sum(num(q, "units") < num(q, "requested") for q in deals),
            meta["partial"],
            k,
        )
        near(sum(val(q, "pnl") > 0 for q in deals), meta["profitable"], k)
        near(sum(sorted(val(q, "pnl") for q in deals)[:-5]), meta["outside_top5"], k)
        near(
            sum(sorted(val(q, "change") for q in days)[:-5]),
            meta["outside_top5_days"],
            k,
        )
        realized = Counter()
        overnight = Counter()
        opened = Counter()
        previous = []
        peak = 0
        for q in deals:
            t, d = num(q, "entry"), num(q, "day")
            previous = [v for v in previous if num(v, "done") >= t]
            require(
                q["symbol"] not in [v["symbol"] for v in previous]
                and sum(v["side"] == q["side"] for v in previous) < 4,
                (k, q["event"]),
            )
            previous.append(q)
            peak = max(peak, len(previous))
            opened[d] += 1
            realized[num(q, "done") // 86400] += val(q, "pnl")
            overnight[d] += val(q, "overnight")
            near(q["prior_nav"], 1000 if d == first else days[d - first - 1]["nav"], k)
        near(peak, meta["peak_slots"], k)
        cash = last = 1000.0
        for day in days:
            d = num(day, "day")
            near(day["entries"], opened[d], k)
            near(day["realized"], realized[d], k)
            cash += realized[d]
            near(day["nav"], cash + overnight[d], k)
            near(day["change"], val(day, "nav") - last, k)
            last = val(day, "nav")
            require(val(day, "low") - 1e-6 <= last <= val(day, "high") + 1e-6, k)
        near(last, meta["final"], k)
        near(max(val(q, "stress") for q in days), meta["stress"], k)
        near(max(val(q, "ratio") for q in days), meta["peak_ratio"], k)
        COUNT["days"] += len(days)
        COUNT[label + "_entries"] += len(deals)
    require(seen == paths, "rank daily paths")
    return ordered


def launch_ledgers():
    """Only dated public derivative endpoints qualify for the restart windows."""
    day0 = date(2021, 1, 1).toordinal()
    anchors = {"ccxt": "2024-05-12", "postman": "2025-03-26", "sdk": "2025-07-17"}
    cal = {
        k: (date.fromisoformat(d).toordinal() + 1 - day0, 2160)
        for k, d in anchors.items()
    }
    tags = [q for q in rows("references", "sources") if q["rules"] == "BASIS"]
    for k, d in anchors.items():
        wanted = "PyPI" if k != "postman" else "GitHub"
        require(
            any(
                q["platform"] == wanted and q["qualification"].startswith(d)
                for q in tags
            ),
            k,
        )
    out = {}
    for pct, limit in [(5, 0.4), (25, 0.75)]:
        label = f"rank_launch_{pct}"
        names = "feed lag period scenario"
        data = unique(label + "_performance", names)
        require(
            set(data)
            == {
                (f, d, p, "net")
                for f in ("aggregate", "raw", "aggressor")
                for d in ("2", "10", "62", "122", "420")
                for p in anchors
            },
            label,
        )
        for k, r in data.items():
            first, end = cal[k[2]]
            require(
                r["last"] == "2026-11-30"
                and date.fromisoformat(r["start"]).toordinal() == first + day0
                and num(r, "days") == end - first
                and num(r, "fraction") == pct,
                k,
            )
            near(
                r["signals"],
                total(
                    r,
                    "restricted busy capped no_quote no_grid too_small no_print thin entered",
                ),
                k,
            )
            near(r["funding"], total(r, "charges receipts"), k)
            near(r["fees"], val(r, "turnover") * 0.0005, k)
            near(r["pnl"], total(r, "gross funding") - total(r, "impact fees"), k)
            near(r["final"], 1000 + val(r, "pnl"), k)
            near(r["cagr"], (val(r, "final") / 1000) ** (365 / (end - first)) - 1, k)
            near(r["no_funding_fixed"], val(r, "pnl") - val(r, "funding"), k)
            require(0 <= val(r, "stress") < 1 and val(r, "peak_ratio") >= 0, k)
            out[(k[2], str(pct), k[0], k[1], "-1")] = val(r, "cagr")
        rank_ledger(label, data, names, cal, pct / 100, limit)
        COUNT["paths"] += len(data)
    return anchors, cal, out


def launch_family(launch):
    from itertools import combinations
    from statistics import median

    anchors, cal, records = launch
    triplets = list(combinations(range(3, 37), 3))
    fixed = unique("rank_family_distribution", "portfolios window fraction")
    comparison = unique("rank_launch_comparison", "period fraction")
    require(
        set(comparison) == {(k, f) for k in anchors for f in ("5", "25")},
        "restart cohorts",
    )
    seen = set()
    for k, g in groupby(
        rows("rank_launch_controls"), key=lambda r: key(r, "period fraction")
    ):
        require(k not in seen, k)
        seen.add(k)
        period, f = k
        first, end = cal[period]
        n = end - first
        q = comparison[k]
        require(
            q["ledger_sha256"] == fixed["all", "whole", f]["ledger_sha256"]
            and q["publication"] == anchors[period]
            and num(q, "days") == n
            and q["last"] == "2026-11-30",
            k,
        )
        require(
            date.fromisoformat(q["start"]).toordinal()
            == date.fromisoformat(q["publication"]).toordinal() + 1,
            k,
        )
        group = list(g)
        require(len(group) == len(triplets) == num(q, "groups"), k)
        for i, (r, t) in enumerate(zip(group, triplets)):
            require(
                num(r, "triplet") == i
                and tuple(num(r, "rank" + str(j)) for j in (1, 2, 3)) == t,
                (k, i),
            )
            require(
                num(r, "reference") == int(t == (6, 18, 36))
                and num(r, "residual") == 0,
                (k, i),
            )
            near(r["cagr"], (val(r, "final") / 1000) ** (365 / n) - 1, (k, i))
            records[period, f, "minute", "60", str(i)] = val(r, "cagr")
        base = val(group[triplets.index((6, 18, 36))], "final")
        near(q["reference_final"], base, k)
        near(q["median"], median(val(r, "final") for r in group), k)
        near(q["positive"], sum(val(r, "final") > 1000 for r in group), k)
        near(q["above"], sum(val(r, "final") > base + 1e-8 for r in group), k)
        near(q["excess"], sum(val(r, "exposure") > 1 for r in group), k)
        near(q["forced"], sum(num(r, "forced") > 0 for r in group), k)
    require(seen == set(comparison) and len(records) == 3 * 11998, "restart family")
    stats = unique("rank_launch_tests", "period block")
    require(
        set(stats) == {(k, b) for k in anchors for b in ("30", "90")}, "restart blocks"
    )
    used = set()
    for k, g in groupby(
        rows("rank_launch_bands"), key=lambda r: key(r, "period block")
    ):
        require(k not in used, k)
        used.add(k)
        scope = stats[k]
        first, end = cal[k[0]]
        n = end - first
        require(
            num(scope, "days") == n
            and num(scope, "family_size") == 11998
            and num(scope, "replications") == 5000
            and num(scope, "scale") == 365,
            k,
        )
        checked = set()
        c = Counter()
        for r in g:
            path = (k[0],) + key(r, "fraction source lag triplet")
            require(path not in checked and path in records, path)
            checked.add(path)
            est = records[path]
            near(r["estimate"], est, path)
            c["positive"] += est > 0
            sd = val(r, "log_sd")
            if sd <= 1e-13:
                require(not r["p_joint"] and not r["p_individual"], path)
                continue
            c["testable"] += 1
            single, joint = val(r, "p_individual"), val(r, "p_joint")
            require(0 < single <= joint <= 1 and 0 < num(r, "nonflat_days") <= n, path)
            near(r["p_across_windows"], min(1, 6 * joint), path)
            lower, upper = val(r, "simultaneous_lower"), val(r, "simultaneous_upper")
            near(
                lower, math.expm1(math.log1p(est) - val(scope, "critical95") * sd), path
            )
            near(
                upper,
                math.expm1(math.log1p(est) + val(scope, "upper_critical95") * sd),
                path,
            )
            c["individual"] += single < 0.05
            c["joint"] += joint < 0.05
            c["across"] += 6 * joint < 0.05
            c["lower_positive"] += lower > 0
            c["lower_target"] += lower >= 0.5
            c["upper_target"] += upper >= 0.5
        require(
            len(checked) == 11998 and all(num(scope, m) == v for m, v in c.items()), k
        )
        COUNT["launch_intervals"] += len(checked)
    require(used == set(stats), "restart summaries")
    COUNT["launch_controls"] += len(triplets) * 6


def rank_dec():
    """Reconstruct December eligibility, signal clocks, cash and open positions."""
    daily = unique("rank_dec_candidates", "symbol kind", "sources")
    nov = unique("rank_dec_november", "symbol")
    four = unique("rank_dec_four_hour", "symbol", "sources")
    require(len(nov) == 682 and len(four) == 71, "December market inventory")
    require(
        set(daily)
        == {(s, "klines") for (s,) in nov} | {(s, "fundingRate") for (s,) in four},
        "December endpoints",
    )
    for (s,), q in nov.items():
        doc = daily[s, "klines"]
        require(num(q, "history") == num(doc, "count") and not num(doc, "invalid"), s)
        require(num(q, "overlap") == num(q, "archive") == num(q, "observations"), s)
        require(not total(q, "days_diff omission extra"), s)
        if not num(q, "archive"):
            require(not num(q, "history"), s)
    for (s,), q in four.items():
        require(num(q, "complete") + num(q, "missing") == num(nov[s,], "history"), s)
        require(
            not num(q, "mismatches") and daily[s, "fundingRate"]["status"] == "ok", s
        )
    alignment = unique("rank_dec_alignment", "rank")
    slots = unique("rank_dec_compare", "execution rank")
    selected = {}
    require(len(alignment) == 36 and len(slots) == 28 * 36, "December ranks")
    for day, parts in groupby(rows("rank_dec_admit"), key=lambda r: r["execution"]):
        cutoff = date.fromisoformat(day).toordinal() - 2
        seen = set()
        count = 0
        amount = math.inf
        for i, r in enumerate(parts, 1):
            s = r["symbol"]
            require(
                s not in seen
                and (s,) in four
                and date.fromisoformat(r["asof"]).toordinal() == cutoff,
                (day, s),
            )
            seen.add(s)
            require(
                i == num(r, "pre") and 5e6 <= val(r, "median30") <= amount, (day, s)
            )
            amount = val(r, "median30")
            if not num(r, "qualified"):
                require(not num(r, "rank"), s)
                continue
            count += 1
            q = slots[day, str(count)]
            require(
                count == num(r, "rank") and q["symbol"] == s == q["symbol_4h"], (day, s)
            )
            near(q["median30"], amount, day)
            near(q["median30_4h"], amount, day)
            if day == "2026-11-30":
                base = alignment[str(count),]
                require(base["previous_pair"] == s, s)
                near(base["median30_frozen"], amount, s)
            elif count in (6, 18, 36):
                selected[day, count] = s
        require(count == 36, day)
    require(len(selected) == 81, "December selection")
    archives = unique("rank_dec_premium", "symbol tag kind", "sources")
    needed = set()
    for (day, _), s in selected.items():
        for j in (0, 1):
            tag = date.fromordinal(date.fromisoformat(day).toordinal() - j).isoformat()
            for kind, n in [("premium", 288), ("premium1", 1440)]:
                k = s, tag, kind
                needed.add(k)
                require(num(archives[k], "usable") == n, k)
    require(needed == set(archives), "December premium inputs")
    signals = {}
    events = 0
    for i, r in enumerate(rows("rank_dec_inputs")):
        d, m = divmod(i, 288)
        t, k = divmod(m, 3)
        rank = (6, 18, 36)[k]
        tag = date(2026, 12, d + 1).isoformat()
        require(
            num(r, "event") == i
            and r["date"] == tag
            and num(r, "rank") == rank
            and num(r, "slot") == t
            and num(r, "day") == d,
            i,
        )
        require(
            r["symbol"] == selected[tag, rank]
            and num(r, "anchor") == d * 86400 + t * 900,
            i,
        )
        require(
            num(r, "one") == num(r, "five") == 3
            and num(r, "visible") == 1
            and not num(r, "mismatches"),
            i,
        )
        level = val(r, "premium_bp")
        side = int(level <= -30) - int(level >= 30)
        require(
            num(r, "signal") == side and num(r, "too_late") == int(d == 26 and t >= 76),
            i,
        )
        require(
            r["symbol"] not in {"PNUTUSDT", "LYNUSDT", "GUAUSDT"}
            and not num(r, "restricted"),
            i,
        )
        require(num(r, "action") == side * (1 - num(r, "too_late")), i)
        if num(r, "action"):
            signals[i] = r
        events += 1
    require(events == 7776, "December signal grid")
    COUNT["rank_decision_slots"] += events
    rules = unique("rank_dec_rules", "symbol day")
    for k, r in rules.items():
        near(r["prior_step"], r["later_step"], k)
        near(r["floor"], r["later_floor"], k)
        require(
            num(r, "known_hours") == num(r, "reference_marks") > 0
            and num(r, "mark_count") == 288
            and num(r, "trade_minutes") == 1440,
            k,
        )
    tapes = unique("rank_dec_seconds", "symbol date feed", "sources")
    require(len(tapes) == 2 * len(rules), "December trade archives")
    for (s, _), q in rules.items():
        raw, agg = [tapes[s + "USDT", q["date"], f] for f in ("raw", "aggregate")]
        for tape in (raw, agg):
            require(
                tape["status"] == "ok"
                and num(tape, "checked") == 1440
                and num(tape, "seconds") == 86400
                and not total(tape, "pre post reverse dupes id_back"),
                s,
            )
            near(tape["volume"], tape["basis"], s)
            near(tape["basis"], raw["basis"], s)
        require(not num(raw, "mismatch") and not num(agg, "gaps"), s)
    summary = unique("rank_dec_performance", "feed fraction")
    require(
        set(summary)
        == {(f, w) for f in ("aggregate", "raw", "aggressor") for w in ("5", "25")},
        "December accounts",
    )
    ledgers = defaultdict(list)
    for r in rows("rank_dec_orders"):
        k = key(r, "feed fraction")
        require(k in summary, k)
        ledgers[k].append(r)
    nav = unique("rank_dec_daily", "feed fraction day")
    require(len(nav) == 27 * 6, "December daily marks")
    for k, q in summary.items():
        deals = ledgers[k]
        seen = set()
        realized, marks, opens = Counter(), Counter(), Counter()
        busy = {}
        require(
            num(q, "signals")
            == len(signals)
            == total(
                q,
                "restricted busy capped no_quote no_grid too_small no_print thin entered",
            ),
            k,
        )
        require(len(deals) == num(q, "entered") and num(q, "days") == 27, k)
        for r in deals:
            i = num(r, "event")
            source = signals[i]
            s = r["symbol"]
            side = num(r, "side")
            d = num(r, "day")
            t, u = num(r, "entry"), num(r, "done")
            require(
                i not in seen
                and s + "USDT" == source["symbol"]
                and side == num(source, "action")
                and r["rank"] == source["rank"],
                (k, i),
            )
            seen.add(i)
            require(
                t == num(source, "anchor") + 62
                and d == t // 86400 <= u // 86400 < 27
                and 14400 <= u - t < 14700
                and not num(r, "residual"),
                (k, i),
            )
            require(t > busy.get(s, -1), (k, s))
            busy[s] = u
            previous = 1000 if not d else val(nav[k + (str(d - 1),)], "nav")
            near(r["prior_nav"], previous, k)
            require(val(r, "budget") <= previous * int(k[1]) / 100 + 1e-6, k)
            gate = rules[s, str(d)]
            near(r["step"], gate["prior_step"], k)
            near(r["minimum"], gate["floor"], k)
            target = num(r, "requested") * val(r, "step")
            require(
                0 < num(r, "units") <= num(r, "requested")
                and target <= val(r, "before") * 0.001 + 1e-6,
                k,
            )
            require(
                val(r, "minimum") - 1e-6
                <= target * val(r, "ref")
                <= val(r, "budget") + 1e-6,
                k,
            )
            qty = val(r, "qty")
            near(qty, val(r, "step") * num(r, "units"), k)
            near(r["opening"], val(r, "px") * (1 + side * 0.0003), k)
            near(r["closing"], val(r, "out") * (1 - side * 0.0003), k)
            near(r["gross"], (val(r, "out") - val(r, "px")) * side * qty, k)
            near(r["fees"], total(r, "opening closing") * qty * 0.0005, k)
            near(r["funding"], total(r, "charges receipts"), k)
            near(
                r["pnl"],
                (val(r, "closing") - val(r, "opening")) * side * qty
                + val(r, "funding")
                - val(r, "fees"),
                k,
            )
            realized[u // 86400] += val(r, "pnl")
            marks[d] += val(r, "overnight")
            opens[d] += 1
        for c in "gross impact funding charges receipts fees pnl".split():
            near(q[c], math.fsum(val(r, c) for r in deals), k)
        near(
            q["turnover"],
            sum(total(r, "opening closing") * val(r, "qty") for r in deals),
            k,
        )
        near(q["outside_top5"], sum(sorted(val(r, "pnl") for r in deals)[:-5]), k)
        near(q["partial"], sum(num(r, "requested") > num(r, "units") for r in deals), k)
        near(q["profitable"], sum(val(r, "pnl") > 0 for r in deals), k)
        near(q["settled"], sum(num(r, "settlements") for r in deals), k)
        require(not total(q, "unresolved proxies"), k)
        cash = 1000
        days = [nav[k + (str(d),)] for d in range(27)]
        for d, r in enumerate(days):
            cash += realized[d]
            near(r["nav"], cash + marks[d], k)
            near(r["entries"], opens[d], k)
        near(q["stress"], max(val(r, "stress") for r in days), k)
        near(q["peak_ratio"], max(val(r, "ratio") for r in days), k)
        near(q["final"], cash, k)
        near(cash, 1000 + val(q, "pnl"), k)
        COUNT["days"] += 27
        COUNT["rank_dec_entries"] += len(deals)
    COUNT["paths"] += len(summary)


def rank_family():
    """Verify every path index, cut, growth rate, band transformation and family tally."""
    from itertools import combinations

    grouped = {}
    original = list(rows("rank_triplets"))
    ref = list(combinations(range(3, 37), 3))
    require(len(ref) == len(original) == 5984, "rank benchmark dimensions")
    distribution = unique("rank_family_distribution", "portfolios window fraction")
    ledger = (ROOT.parent / "replay.cpp").read_bytes()
    marker = b"double budget=min(.05*prev,.40*prev-used);"
    require(
        ledger.count(marker) == 1 and len(distribution) == 18,
        "frozen source expression",
    )
    for f in ("5", "25"):
        source = (
            ledger
            if f == "5"
            else ledger.replace(marker, b"double budget=min(.25*prev,.75*prev-used);")
        )
        h = hashlib.sha256(source).hexdigest()
        group = list(rows("rank_family_" + f))
        require(len(group) == len(ref), f)
        for i, (r, t) in enumerate(zip(group, ref)):
            require(
                tuple(num(r, "rank" + str(k)) for k in (1, 2, 3)) == t
                and (r["source"] == "True") == (t == (6, 18, 36)),
                (f, i),
            )
            if f == "5":
                for c in (
                    "whole",
                    "final",
                    "stress",
                    "entries",
                    "days",
                    "pre",
                    "later",
                ):
                    near(r[c], original[i][c], (t, c))
            near(r["final"], (val(r, "whole") + 1) * 1000, t)
            near(r["final"], (val(r, "pre") + 1) * (val(r, "later") + 1) * 1000, t)
            require(num(r, "residual") == 0 and val(r, "worst_margin") > 0, t)
            grouped[f, "minute", 60, i] = (val(r, "whole"), val(r, "later"))
        chosen = next(r for r in group if r["source"] == "True")
        cohort = sorted(group, key=lambda r: val(r, "pre"), reverse=True)
        require(val(cohort[598], "pre") > val(cohort[599], "pre"), "no split tie")
        for p, s in (
            ("all", group),
            ("pre_top_tenth", cohort[:599]),
            ("pre_other", cohort[599:]),
        ):
            for span in ("pre", "later", "whole"):
                k = (p, span, f)
                r = distribution[k]
                values = sorted(val(q, span) for q in s)
                base = val(chosen, span)
                require(len(values) == num(r, "groups") and r["ledger_sha256"] == h, k)
                near(sum(y > 0 for y in values), r["positive"], k)
                near(r["benchmark"], base, k)
                near(sum(y > base for y in values), r["above"], k)
                near(math.fsum(values) / len(values), r["mean"], k)
                for q, col in (
                    (0.05, "p05"),
                    (0.25, "p25"),
                    (0.5, "median"),
                    (0.75, "p75"),
                    (0.95, "p95"),
                ):
                    sidx = (len(values) - 1) * q
                    near(
                        r[col],
                        values[int(sidx)] * (1 - sidx % 1)
                        + values[math.ceil(sidx)] * (sidx % 1),
                        k,
                    )
    for f, name in (("5", "rank_second"), ("25", "rank_budget")):
        d = defaultdict(dict)
        for r in rows(name + "_daily"):
            if (
                r["period"] == "whole"
                and r["scenario"] == "net"
                and num(r, "day") in (1460, 2159)
            ):
                d[r["feed"], num(r, "lag")][num(r, "day")] = val(r, "nav")
        require(len(d) == 15, f)
        for (src, lag), values in d.items():
            grouped[f, src, lag, -1] = (
                values[2159] / 1000 - 1,
                values[2159] / values[1460] - 1,
            )
    panels = unique("rank_family_tests", "period block")
    require(len(grouped) == 11998 and len(panels) == 4, "overlapping strategies")
    order = {}
    visited = set()
    for k, g in groupby(
        rows("rank_family_bands"), key=lambda r: key(r, "period block")
    ):
        require(k not in visited, k)
        visited.add(k)
        stats = panels[k]
        length = 2160 if k[0] == "whole" else 699
        require(
            num(stats, "family_size") == num(stats, "testable") == 11998
            and num(stats, "replications") == 5000
            and num(stats, "scale") == 365
            and num(stats, "days") == length,
            k,
        )
        seen = set()
        c = Counter()
        for i, r in enumerate(g):
            ident = r["fraction"], r["source"], num(r, "lag"), num(r, "triplet")
            require(
                num(r, "path") == i
                and order.setdefault(i, ident) == ident
                and ident not in seen,
                (k, i),
            )
            seen.add(ident)
            mean = math.log1p(grouped[ident][int(k[0] == "later")]) * 365 / length
            near(r["estimate"], math.expm1(mean), ident)
            sd = val(r, "log_sd")
            require(
                sd > 0
                and 0 < num(r, "nonflat_days") <= length
                and 0 < val(r, "p_individual") <= val(r, "p_joint") <= 1
                and val(r, "lower") < val(r, "upper"),
                (k, i),
            )
            near(
                r["simultaneous_lower"],
                math.expm1(mean - val(stats, "critical95") * sd),
                ident,
            )
            near(
                r["simultaneous_upper"],
                math.expm1(mean + val(stats, "upper_critical95") * sd),
                ident,
            )
            c["positive"] += mean > 0
            c["single_positive"] += val(r, "p_individual") < 0.05
            c["adjusted_positive"] += val(r, "p_joint") < 0.05
            c["lower_positive"] += val(r, "simultaneous_lower") > 0
            c["lower_target"] += val(r, "simultaneous_lower") >= 0.5
            c["upper_target"] += val(r, "simultaneous_upper") >= 0.5
        require(seen == grouped.keys(), k)
        for name, v in c.items():
            near(stats[name], v, (name, k))
    require(visited == panels.keys(), "family periods")
    COUNT["rank_family_tests"] += len(visited) * len(grouped)


def rank_margin():
    data = unique("rank_margin", "feed lag period fraction")
    refs = {
        f: unique(label + "_performance", "feed lag period scenario")
        for f, label in (("5", "rank_second"), ("25", "rank_budget"))
    }
    require(len(data) == 60, "squeeze conditions")
    seen = set()
    for k, g in groupby(
        rows("rank_margin_days"), key=lambda x: key(x, "feed lag period fraction")
    ):
        require(k in data and k not in seen, k)
        seen.add(k)
        r = data[k]
        ref = refs[k[-1]][k[:3] + ("net",)]
        near(r["peak"], ref["stress"], k)
        days = list(g)
        span = {"whole": range(2160), "late": range(1461, 2160)}[k[2]]
        require([num(q, "day") for q in days] == list(span), k)
        near(len(days), r["days"], k)
        near(r["short_blocks"], sum(num(q, "has_short") for q in days), k)
        near(r["merged"], sum(num(q, "merged") for q in days), k)
        for q in days:
            require(
                0 <= num(q, "merged") <= num(q, "has_short") <= 288
                and (num(q, "has_short") > 0) == bool(q["shock"]),
                k,
            )
            require(
                all(
                    val(q, label) <= val(q, "normal") + 1e-8
                    for label in ("one", "two", "all")
                ),
                k,
            )
        for label in ("normal", "two", "all", "one"):
            near(r[label + "_min"], min(val(q, label) for q in days), k)
            near(r[label + "_days"], sum(val(q, label) <= 0 for q in days), k)
        require(
            0 < val(r, "bar_low") <= val(r, "bar_high")
            and 0 < val(r, "largest") <= val(r, "total_short") <= val(r, "exposure")
            and num(r, "block") // 288 == num(r, "day"),
            k,
        )
        near(r["margin"], val(r, "equity") - 0.05 * val(r, "exposure"), k)
        near(r["shock"], val(r, "margin") / (1.05 * val(r, "largest")), k)
        near(r["shock"], min(val(q, "shock") for q in days if q["shock"]), k)
        near(r["shock"], days[num(r, "day") - span.start]["shock"], k)
        require((val(r, "shock") <= 11.31) == (num(r, "one_days") > 0), k)
    require(seen == data.keys(), "rank pressure timelines")
    COUNT["rank_stress_checks"] += len(data)


def rank_budget():
    names = "feed lag period scenario"
    ref = unique("rank_second_performance", names)
    data = unique("rank_budget_performance", names)
    cal = {"whole": (0, 2160), "late": (1461, 2160)}
    require(
        len(data) == 90
        and data.keys()
        == {k for k in ref if k[2] in cal and k[3] in ("net", "stress", "adverse")},
        "capital tests",
    )
    for k, r in data.items():
        low = ref[k]
        for x, y in (
            ("final", "final"),
            ("turnover", "turnover"),
            ("stress", "stress"),
            ("ratio", "peak_ratio"),
            ("short", "partial"),
            ("unresolved", "unresolved"),
            ("outside_top5", "outside_top5"),
        ):
            near(r["prior_" + x], low[y], k)
        near(r["signals"], low["signals"], k)
        near(r["days"], low["days"], k)
        near(r["single"], 0.25, k)
        near(r["cap"], 0.75, k)
        near(r["replicated"], num(low, "entered") if k[3] == "net" else 0, k)
        near(
            r["signals"],
            total(
                r,
                "restricted busy capped no_quote no_grid too_small no_print thin entered",
            ),
            k,
        )
        near(r["funding"], total(r, "charges receipts"), k)
        near(r["fees"], val(r, "turnover") * 0.0005, k)
        near(r["pnl"], total(r, "gross funding") - total(r, "fees impact"), k)
        near(r["final"], 1000 + val(r, "pnl"), k)
        near(r["cagr"], (val(r, "final") / 1000) ** (365 / num(r, "days")) - 1, k)
        require(
            0 < val(r, "allocation_value") <= val(r, "request_value") + 1e-7
            and (num(r, "unresolved") > 0) == (num(r, "max_extra") >= 300)
            and num(r, "flags")
            == int(val(r, "peak_ratio") > 1 or num(r, "unresolved") > 0),
            k,
        )
    rank_ledger("rank_budget", data, names, cal, 0.25, 0.75)
    COUNT["paths"] += len(data)


def rank_challenges():
    sources = unique("rank_quotes", "identity day", "sources")
    require(len(sources) == 68, "rank book coverage")
    for k, r in sources.items():
        require(r["status"] in ("ok", "absent"), k)
        if r["status"] == "ok":
            require(
                num(r, "accepted") > 0 and re.fullmatch("[0-9a-f]{64}", r["sha256"]), k
            )
    checks = unique("rank_checks", "feed lag period scenario mask")
    require(len(checks) == 105, "timing and adverse days")
    primary = unique("rank_second_performance", "feed lag period scenario")
    labels = ("aggregate", "raw", "aggressor")
    grouped = defaultdict(list)
    for r in rows("rank_book_orders"):
        k = key(r, "feed lag period scenario") + ("",)
        require(k in checks, k)
        grouped[k].append(r)
        f, lag, period, scene, _ = k
        require(
            period == "book"
            and num(r, "entry") % 900 == int(lag)
            and 867 <= num(r, "entry") // 86400 <= num(r, "done") // 86400 < 1185,
            k,
        )
        sign = num(r, "side")
        slip = {"quote": 1, "net": 3, "fee_only": 0}[scene] * 1e-4
        near(val(r, "px") * (1 + sign * slip), r["opening"], k)
        near(val(r, "out") * (1 - sign * slip), r["closing"], k)
        near(r["fees"], val(r, "qty") * total(r, "opening closing") * 0.0005, k)
        near(
            r["pnl"],
            sign * val(r, "qty") * (val(r, "closing") - val(r, "opening"))
            + val(r, "funding")
            - val(r, "fees"),
            k,
        )
    require(len(grouped) == 45, "quotes and prints")
    for k, r in checks.items():
        f, lag, p, scene, mask = k
        near(r["final"], 1000 + val(r, "pnl"), k)
        near(r["pnl"], total(r, "gross funding") - total(r, "impact fees"), k)
        near(r["fees"], val(r, "turnover") * 0.0005, k)
        near(r["cagr"], (val(r, "final") / 1000) ** (365 / num(r, "days")) - 1, k)
        if p == "book":
            require(num(r, "signals") == 562 and num(r, "days") == 318, k)
            require((f in labels and scene == "net") or f in ("half", "full"), k)
            near(r["entered"], len(grouped[k]), k)
            near(r["pnl"], sum(val(t, "pnl") for t in grouped[k]), k)
        else:
            require(
                mask in ("shock", "disputed")
                and f in labels
                and p in ("whole", "late")
                and scene == "net",
                k,
            )
            near(r["baseline"], primary[k[:4]]["pnl"], k)
            near(r["flash_change"], primary[k[:4]]["shock"], k)
            require(num(r, "touched") >= num(r, "on_date"), k)
    signal = unique("rank_book_signals", "event lag")
    require(len(signal) == 562 * 5, "quote opportunities")
    for k, r in signal.items():
        if r["quoted"] == "True":
            require(
                0 <= val(r, "age_ms") <= 5000
                and val(r, "amount") > 0
                and val(r, "spread") > 0,
                k,
            )
        else:
            near(r["amount"], 0, k)
    for k, g in grouped.items():
        if k[0] in ("half", "full"):
            for t in g:
                sample = signal[(t["event"], k[1])]
                require(
                    sample["quoted"] == "True" and sample["symbol"] == t["symbol"], k
                )
                near(t["px"], sample["price"], k)
                require(
                    val(t, "px") * val(t, "qty")
                    <= (0.5 if k[0] == "half" else 1.0) * val(sample, "amount") + 1e-5,
                    k,
                )
    diffs = unique("rank_book_matches", "feed quote lag")
    require(len(diffs) == 30, "rank matched books")
    for (f, b, lag), r in diffs.items():
        x = checks[(f, lag, "book", "net", "")]
        y = checks[(b, lag, "book", "quote", "")]
        near(x["entered"], total(r, "both only_trades"), f)
        near(y["entered"], total(r, "both only_quotes"), b)
        near(x["pnl"], total(r, "common_trades extra_trades"), f)
        near(y["pnl"], total(r, "common_quotes extra_quotes"), b)
    conflicts = unique("rank_conflicts", "identity day")
    require(len(conflicts) == 617, "trade day conflicts")
    counts = Counter()
    for r in rows("rank_legs"):
        k = key(r, "symbol day")
        col = conflicts[k]
        for c, name in (
            ("raw_diff", "abs_ratio_raw"),
            ("agg_diff", "abs_ratio_agg"),
            ("raw_weight", "coverage_raw"),
        ):
            if r[c] or col[name]:
                near(r[c], col[name], k)
        counts[r["feed"], r["lag"], r["leg"]] += 1
    for (f, d, p, s), r in primary.items():
        if p == "whole" and s == "net":
            near(counts[f, d, "open"], r["entered"], f)
            near(counts[f, d, "exit"], r["entered"], f)
    COUNT["paths"] += len(checks)
    COUNT["rank_quote_orders"] += sum(map(len, grouped.values()))


def monthly_locate(aggregate=False):
    label = "rank_agg_month" if aggregate else "rank_month"
    primary = unique("rank_prints", "identity date", "sources")
    aggregated = unique("rank_seconds", "identity date", "sources")
    big = sorted(
        k
        for k, r in (aggregated if aggregate else primary).items()
        if val(r, "basis") > 0 and val(r, "abs_usd") > 0.01 * val(r, "basis")
    )
    archive = unique(label, "identity date scope kind", "sources")
    totals = unique(label, "identity date")
    require(
        sorted(totals) == big[:6] and len(archive) == 4 * len(totals),
        "rank monthly packages",
    )
    seen = set()
    for k, g in groupby(rows(label + "_detail"), key=lambda r: key(r, "identity date")):
        require(k in totals and k not in seen, k)
        seen.add(k)
        stats = totals[k]
        days = list(g)
        require(
            len(days) == 1440
            and all(num(r, "minute") == i for i, r in enumerate(days)),
            k,
        )
        near(sum(num(a, "clocks") for a in days), stats["clocks"], k)
        near(sum(val(a, "daily") for a in days), stats["daily"], k, 0.001)
        for tag, scope in (
            ("klines", "daily"),
            ("aggTrades", "daily"),
            ("trades", "daily"),
            ("aggTrades" if aggregate else "trades", "monthly"),
        ):
            z = archive[k + (scope, tag)]
            if z["status"] == "size":
                require(
                    scope == "monthly"
                    and (num(z, "bytes") == 0 or num(z, "bytes") > 1000000000),
                    k,
                )
                continue
            require(
                z["status"] == "ok" and re.fullmatch("[0-9a-f]{64}", z["sha256"]), k
            )
            if tag == "klines":
                require(num(z, "rows") == 1440, k)
                continue
            if scope == "daily":
                src = primary[k] if tag == "trades" else aggregated[k]
                require(src["sha256"] == z["sha256"], k)
            field = (
                "monthly"
                if scope == "monthly"
                else ("raw" if tag == "trades" else "aggregate")
            )
            diff = [val(row, field) - val(row, "daily") for row in days]
            near(sum(diff), stats[field + "_difference"], k, 0.02)
            near(sum(abs(a) for a in diff), stats[field + "_abs"], k, 0.02)
            near(
                sum(val(row, field) for row in days), stats[field + "_volume"], k, 0.02
            )
            near(-min(diff), stats[field + "_largest_shortfall"], k, 0.02)
            require(
                num(stats, field + "_different_target_from_raw")
                <= num(stats, "clocks"),
                k,
            )
        near(stats["raw_different_from_daily_raw"], 0, k)
        near(stats["aggregate_different_from_daily_agg"], 0, k)
    require(seen == totals.keys(), "rank detail analysis")
    COUNT["rank_monthly_comparisons"] += len(seen)


def quote_holes():
    px = unique("rank_quote_month", "symbol day", "sources")
    require(
        len(px) == 3 and {k[0] for k in px} == {"CFX", "ADA", "NEAR"}, "quote month"
    )
    for k, r in px.items():
        require(re.fullmatch("[0-9a-f]{64}", r["sha256"]) and num(r, "bytes") > 0, k)
        near(r["seconds"], 86400, k)
        near(r["daily_fresh"], total(r, "both lost"), k)
        near(r["monthly_fresh"], total(r, "both restored"), k)
    windows = unique("rank_gap_observations", "symbol date lag")
    require(len(windows) == 15, "gap clocks")
    for k, r in windows.items():
        require(
            k[:2] in px
            and val(r, "daily_age") > 5
            and num(r, "clock") % 900 == num(r, "lag"),
            k,
        )
        require(
            val(r, "raw_volume") >= val(r, "aggressor_volume") >= 0
            and val(r, "minute_volume") >= 0,
            k,
        )
    base = unique("rank_checks", "feed lag period scenario mask")
    summaries = unique("rank_gap_performance", "feed lag")
    require(len(summaries) == 25, "gap scenarios")
    groups = defaultdict(list)
    for r in rows("rank_gap_orders"):
        k = key(r, "feed lag")
        require(k in summaries and r["scenario"] == "quote", k)
        groups[k].append(r)
        side = num(r, "side")
        adjustment = 0.0001 + 0.0002 * num(r, "trade_entry")
        near(val(r, "opening"), val(r, "px") * (1 + side * adjustment), k)
        weight = val(r, "trade_exit_weight")
        near(
            r["closing"],
            val(r, "out") * (1 - side * 0.0001) - side * 0.0002 * weight,
            k,
        )
        near(r["fees"], total(r, "opening closing") * val(r, "qty") * 0.0005, k)
        near(
            r["pnl"],
            (val(r, "closing") - val(r, "opening")) * val(r, "qty") * side
            + val(r, "funding")
            - val(r, "fees"),
            k,
        )
        if k[0] in ("daily", "monthly"):
            require(not weight and num(r, "trade_entry") == 0, k)
    require(groups.keys() == summaries.keys(), "supplement ledgers")
    for (feed, lag), r in summaries.items():
        k = (feed, lag)
        x = groups[k]
        near(len(x), r["entered"], k)
        near(r["pnl"], sum(val(q, "pnl") for q in x), k)
        near(r["final"], 1000 + val(r, "pnl"), k)
        near(
            r["final_less_unresolved"],
            1000 + sum(val(q, "pnl") for q in x if num(q, "residual") == 0),
            k,
        )
        near(r["proxy_entries"], sum(num(q, "trade_entry") for q in x), k)
        near(r["proxy_exits"], sum(val(q, "trade_exit_weight") > 0 for q in x), k)
        near(
            r["proxy_pnl"],
            sum(
                val(q, "pnl")
                for q in x
                if num(q, "trade_entry") or val(q, "trade_exit_weight") > 0
            ),
            k,
        )
        if feed == "daily":
            y = base["half", lag, "book", "quote", ""]
            for col in ("final", "entered", "unresolved", "fees", "stress"):
                near(r[col], y[col], k)
    COUNT["paths"] += len(summaries)


def funding_times(ranks=False):
    """The extrema are bounds on the original positions, not new account paths."""
    label = "rank_shift" if ranks else "funding_shift"
    cols = "feed lag period" if ranks else "asset period rule"
    data = unique(label, cols)
    refs = {}
    groups = defaultdict(list)
    if ranks:
        for q in rows("rank_second_performance"):
            if q["scenario"] == "net" and q["period"] in ("whole", "late"):
                refs[key(q, cols)] = q
        for r in rows("rank_contributions"):
            k = key(r, cols)
            near(r["pnl"], total(r, "gross funding") - total(r, "fees impact"), k)
            groups[k].append(r)
    else:
        for asset in ("BTC", "ETH"):
            for extra in ("", "extra_"):
                for r in rows(asset.lower() + "_" + extra + "performance"):
                    if r["scenario"] == "standard" and r["period"] in ("whole", "late"):
                        refs[(asset, r["period"], r["rule"])] = r
    require(len(data) == (30 if ranks else 116) and data.keys() <= refs.keys(), label)
    seen = set()
    paid = defaultdict(Counter)
    count = 0
    for r in rows(label + "_payments"):
        k = key(r, cols)
        require(k in data, k)
        value = val(r, "paid_now")
        if ranks:
            sec = num(r, "bill")
            tag = k + (r["symbol"], sec)
            near(num(r, "ms") // 1000 - 1609459200, sec, k)
            near(num(r, "entry_distance"), sec - num(r, "entry"), k)
            near(num(r, "exit_distance"), num(r, "done") - sec, k)
            price, step = val(r, "mark"), val(r, "step")
            if r["symbol"] == "RIVER":
                require(r["proxy"] == "False" and num(r, "interval") > 0, k)
        else:
            tag = k + (num(r, "fundingTime"),)
            price, step = val(r, "px"), 0.001
        require(tag not in seen and num(r, "covered") == int(val(r, "units") != 0), tag)
        seen.add(tag)
        near(-val(r, "units") * price * step * val(r, "rate"), value, k, 2e-7)
        lo, hi = val(r, "worst"), val(r, "best")
        require(
            val(r, "stress_low") <= lo + 1e-8 and val(r, "stress_high") >= hi - 1e-8, k
        )
        for col in ("paid_now", "cash_early", "cash_late"):
            require(lo - 1e-8 <= val(r, col) <= hi + 1e-8, k)
        if num(r, "timing_changes") == 0:
            near(lo, hi, k)
        c = paid[k]
        c["count"] += num(r, "covered")
        c["affected"] += num(r, "timing_changes")
        c["candidates"] += 1
        c["receipts"] += max(value, 0.0)
        c["paid"] += max(-value, 0.0)
        for col in (
            "cash_early",
            "cash_late",
            "worst",
            "best",
            "stress_low",
            "stress_high",
        ):
            c[col] += val(r, col)
        count += 1
    for k, r in data.items():
        ref = refs[k]
        c = paid[k]
        near(r["final"], ref["final"], k)
        near(
            r["cash"],
            val(ref, "funding") if ranks else val(ref, "received") - val(ref, "paid"),
            k,
        )
        near(r["count"], num(ref, "settled" if ranks else "funding_n"), k)
        near(r["zero"], val(r, "final") - val(r, "cash"), k)
        near(r["pay_only"], val(r, "zero") - val(r, "paid"), k)
        near(r["cash"], val(r, "receipts") - val(r, "paid"), k)
        for col in ("receipts", "paid", "count", "affected", "candidates"):
            near(c[col], r[col], k)
        for col in (
            "cash_early",
            "cash_late",
            "worst",
            "best",
            "stress_low",
            "stress_high",
        ):
            near(val(r, "zero") + c[col], r[col], k)
        if ranks:
            a = groups[k]
            near(r["final"], 1000 + sum(val(q, "pnl") for q in a), k)
            near(r["cash"], sum(val(q, "funding") for q in a), k)
            near(ref["entered"], sum(num(q, "trades") for q in a), k)
            for name, col, excluded in [
                ("pnl", "top_asset", "less_top"),
                ("funding", "biggest_credit", "less_credit_asset"),
            ]:
                top = max(a, key=lambda q: val(q, name))
                require(r[col] == top["symbol"], k)
                near(r[excluded], val(r, "final") - val(top, "pnl"), k)
    COUNT[label + "_bills"] += count


def premium_time():
    """Reconstruct scheduled poll availability and interval-clock checks."""
    raw = list(rows("premium_sync"))
    probes = {}
    for i, r in enumerate(raw):
        winner = min(
            range(max(0, i - 6), i + 1),
            key=lambda j: num(raw[j], "recv") - num(raw[j], "sent"),
        )
        p = raw[winner]
        require(num(r, "pick") == winner, "calibration")
        near(
            r["offset"], num(p, "server") - 0.5 * total(p, "sent recv"), "clock offset"
        )
        near(r["uncertainty"], (num(p, "recv") - num(p, "sent")) * 0.5, "delay width")
        probes[num(r, "recv")] = r
    require(0 < len(probes) <= 30, "clock count")
    source = list(rows("premium_history", "sources"))
    require(
        len(source) == 5
        and all(
            num(r, "bytes") > 0
            and num(r, "bars") >= 31
            and re.fullmatch("[0-9a-f]{64}", r["sha256"])
            for r in source
        ),
        "premium final comparison",
    )
    samples = unique("premium_requests", "boundary symbol offset")
    start = (date(2026, 12, 29) - date(1970, 1, 1)).days * 86400000 + (
        17 * 60 + 45
    ) * 60000
    symbols = ["HYPEUSDT", "WLDUSDT", "QNTUSDT", "BTCUSDT", "ETHUSDT"]
    times = list(range(start, start + 28 * 300000, 300000))
    records = defaultdict(list)
    for k, r in samples.items():
        t, s, offset = num(r, "boundary"), r["symbol"], num(r, "offset")
        require(
            t in times and s in symbols and offset in (100, 1000, 8000, 60000, 118000),
            k,
        )
        probe = max(u for u in probes if u <= num(r, "sent"))
        near(num(r, "calibrated") - probe, 0, k)
        near(r["uncertainty"], probes[probe]["uncertainty"], k)
        near(r["correction"], probes[probe]["offset"], k)
        near(r["delay"], num(r, "recv") - t + val(r, "correction"), k)
        require(
            0 <= num(r, "recognized") <= num(r, "visible") == int(num(r, "seen") == 3)
            and 0 <= num(r, "revisions") <= num(r, "seen") <= 3
            and num(r, "recv") >= num(r, "sent") >= t + offset
            and (r["status"] == "ok" or num(r, "seen") == 0),
            k,
        )
        records[t, s].append(r)
    totals = unique("premium_visibility", "group lag outbound")
    for group, syms in (
        ("ranks", symbols[:3]),
        ("major", symbols[3:]),
        ("all", symbols),
    ):
        for lag in (2000, 10000, 62000, 122000):
            for out in (0, 100, 500):
                cut = lag - out
                key_ = (group, str(lag), str(out))
                target = totals[key_]
                counts = Counter()
                for s in syms:
                    for t in times:
                        g = sorted(records[t, s], key=lambda r: num(r, "recv"))
                        counts["n"] += 1
                        counts["attempts"] += len(g)
                        counts["errors"] += sum(r["status"] != "ok" for r in g)
                        closed = [
                            r
                            for r in g
                            if num(r, "recognized") and val(r, "delay") >= 0
                        ]
                        counts["first_n"] += bool(closed)
                        counts["lower"] += any(
                            total(r, "delay uncertainty") <= cut
                            and val(r, "delay") >= val(r, "uncertainty")
                            for r in closed
                        )
                        counts["upper"] += any(
                            val(r, "delay") - val(r, "uncertainty") <= cut
                            for r in closed
                        )
                        for name, revision in (
                            ("visible", "visible_revised"),
                            ("recognized", "revised"),
                        ):
                            v = [
                                r
                                for r in g
                                if num(r, name) and 0 <= val(r, "delay") <= cut
                            ]
                            counts[name] += bool(v)
                            counts[revision] += bool(v and num(v[-1], "revisions"))
                for item, actual in counts.items():
                    near(target[item], actual, (key_, item))
    require(len(totals) == 36, "premium clock summaries")
    segments = unique("premium_segments", "group lag outbound window")
    require(len(segments) == 72, "premium timing windows")
    for k, r in totals.items():
        initial = segments[k + ("earlier",)]
        final = segments[k + ("last_seven",)]
        near(3 * num(final, "n"), initial["n"], k)
        for column in "n attempts errors visible recognized lower upper revised visible_revised first_n".split():
            near(r[column], num(initial, column) + num(final, column), k)
    COUNT["premium_polls"] += len(samples)


def premium_grid():
    src = unique("premium_grid", "symbol period", "sources")
    size = month_count = 0
    for (s, p), r in src.items():
        monthly = len(p) == 7
        require(
            r["url"].endswith(p + ".zip")
            and ("/monthly/" if monthly else "/daily/") in r["url"],
            (s, p),
        )
        require((s, p[:7]) in src and r["data"] == src[s, p[:7]]["data"], (s, p))
        near(r["rows"], total(r, "duplicate invalid available"), (s, p))
        if r["status"] == "ok":
            require(
                num(r, "bytes") > 0 and re.fullmatch("[a-f0-9]{64}", r["sha256"]),
                (s, p),
            )
        else:
            require(r["status"] == "404" and num(r, "available") == 0, (s, p))
        require(
            0 <= num(r, "restored") <= num(r, "available")
            and 0 <= num(r, "known") <= num(r, "expected")
            and num(r, "expected") % 1440 == 0
            and monthly == (num(r, "expected") > 0),
            (s, p),
        )
        month_count += monthly
        size += num(r, "expected")
    require(month_count == 1622 and size == 9002 * 1440, "panel contract coverage")
    audit = unique("premium_grid_exceptions", "day slot rank")
    sums = {}
    conditional = unique("premium_minute_signals", "day slot rank")
    cols = ("reference", "aligned", "last_early", "all_early")
    for start, span in ((0, "whole"), (1461, "late")):
        for name in cols:
            c = Counter()
            c["points"] = c["eligible"] = c["overlap"] = c["shared"] = (
                (2160 - start) * 96 * 3
            )
            sums[span, name] = c
    for k, r in audit.items():
        d, s, h = map(int, k)
        ok = num(r, "eligible")
        require(0 <= d < 2160 and 0 <= s < 96 and h in (6, 18, 36) and ok in (0, 1), k)
        x = tuple(num(r, j) for j in cols)
        require(all(v in (1, 0, -1, -99) for v in x) and (any(x) or not ok), k)
        a = x[0]
        if ok and abs(a) == 1:
            require(k in conditional and a == num(conditional[k], "signed"), k)
        for span in ("whole", "late") if d >= 1461 else ("whole",):
            for name, b in zip(cols, x):
                c = sums[span, name]
                c["eligible"] -= not ok
                c["shared"] -= not ok or -99 in x
                common = ok and a != -99 and b != -99
                c["overlap"] -= not common
                if not ok:
                    continue
                c["reference_unknown"] += a == -99
                c["unknown"] += b == -99
                c["reference"] += abs(a) == 1
                c["triggers"] += abs(b) == 1
                c["common_triggers"] += abs(b) == 1 and -99 not in x
                c["unpaired_ref"] += abs(a) == 1 and b == -99
                c["unpaired_new"] += a == -99 and abs(b) == 1
                if common:
                    c["retained"] += a == b and a != 0
                    c["switched"] += a == -b and a != 0
                    c["missed"] += a != 0 and b == 0
                    c["added"] += a == 0 and b != 0
    totals = unique("premium_grid_counts", "period scenario")
    require(
        sums.keys() == totals.keys()
        and sums["whole", "reference"]["reference"] == len(conditional),
        "reference selection",
    )
    for k, c in sums.items():
        for label in "points eligible overlap shared reference_unknown unknown reference triggers common_triggers unpaired_ref unpaired_new retained switched missed added".split():
            near(totals[k][label], c[label], (k, label))
    data = unique("premium_grid_performance", "coverage period scenario")
    require(len(data) == 16, "premium sensitivity paths")
    ranked = defaultdict(list)
    for r in rows("premium_grid_orders"):
        k = key(r, "coverage period scenario")
        require(k in data and num(r, "end") >= num(r, "start"), k)
        ranked[k].append(val(r, "net"))
    ref = unique("rank_performance", "rule cohort scope period scenario")
    for k, r in data.items():
        sample, span, name = k
        signed_assets(r)
        near(r["nav_diff"], 0, k)
        near(r["stress_diff"], 0, k)
        near(
            r["intended"],
            sums[span, name]["triggers" if sample == "own" else "common_triggers"],
            k,
        )
        pnl = sorted(ranked[k])
        near(r["entries"], len(pnl), k)
        near(r["final"], 1000 + math.fsum(pnl), k)
        near(r["outside_top5"], math.fsum(pnl[:-5]), k)
        if sample == "own" and name == "reference":
            for col in ("final", "entries", "stress_dd", "outside_top5", "intended"):
                near(
                    r[col],
                    ref["BASIS", "sample", "all", span, "standard"][col],
                    (k, col),
                )
    daily("premium_grid_daily", data, "coverage period", only=lambda r: True)
    COUNT["premium_1m_grid"] += 2160 * 96 * 3


def premium_archive():
    docs = unique("premium_minute_days", "symbol day", "sources")
    x = unique("premium_minute_signals", "event")
    require(len(docs) == 546 and len(x) == 9146, "archive coverage")
    totals = Counter()
    for i, row in enumerate(x.values()):
        k = (
            row["symbol"],
            date.fromordinal(
                date(2021, 1, 1).toordinal() + num(row, "archive_day")
            ).isoformat(),
        )
        require(
            num(row, "event") == i
            and k in docs
            and num(row, "rank") in (6, 18, 36)
            and 0 <= num(row, "slot") < 96
            and num(row, "archive_day") == num(row, "day") - int(num(row, "slot") == 0),
            (k, i),
        )
        b = val(row, "reference_bp")
        require(
            abs(b) >= 30 - 1e-8
            and abs(num(row, "signed")) == 1
            and b * num(row, "signed") < 0,
            (i, b),
        )
        totals[k] += 1
        for label in ("aligned", "last_early", "all_early"):
            n = num(row, label + "_missing")
            different = num(row, label + "_different")
            require(0 <= n <= 3 and 0 <= different <= 3 - n, (i, label, n))
            sign = num(row, label)
            if n:
                require(sign == -99 and not row[label + "_bp"], (i, label))
                continue
            v = val(row, label + "_bp")
            require(
                sign in (-1, 0, 1)
                and (abs(v) <= 30 + 1e-8 if sign == 0 else v * sign <= -30 + 1e-8),
                (i, label, v),
            )
            if different == 0:
                near(b, v, (i, label))
    for k, row in docs.items():
        low = num(row, "daily_missing")
        require(
            low in (0, 1)
            and ("/monthly/" if low else "/daily/") in row["url"]
            and row["url"].endswith((k[1][:7] if low else k[1]) + ".zip")
            and num(row, "signals") == totals[k] > 0,
            k,
        )
        if row["status"] == "ok":
            require(
                num(row, "bytes") > 0 and re.fullmatch("[a-f0-9]{64}", row["sha256"]), k
            )
        else:
            require(low and row["status"] == "404" and num(row, "available") == 0, k)
        near(row["rows"], total(row, "duplicate invalid available"), k)
        require(0 <= num(row, "available") <= 1440, k)
    COUNT["premium_1m_signals"] += len(x)


def premium_error_check():
    """Replay the latest available row before each fixed decision deadline."""
    sources = defaultdict(list)
    for label, kind in [
        ("primary", "premium_requests"),
        ("additional", "premium_extra_requests"),
    ]:
        for r in rows(kind):
            sources[label, r.get("interval", "5")].append(r)
    check = unique("premium_errors", "schedule interval clock group lag outbound")
    require(len(check) == 112, "deadline error cases")
    for k, q in check.items():
        z = sources[k[:2]]
        limit = num(q, "lag") - num(q, "outbound")
        visible, closed, keys = {}, {}, set()
        for r in sorted(z, key=lambda item: num(item, "recv")):
            if k[2] == "quarter" and num(r, "boundary") % 900000:
                continue
            if k[3] == "ranks" and r["symbol"] in ("BTCUSDT", "ETHUSDT"):
                continue
            event = key(r, "symbol boundary")
            keys.add(event)
            if 0 <= val(r, "delay") <= limit:
                if num(r, "visible"):
                    visible[event] = r
                if num(r, "recognized"):
                    closed[event] = r
        require(set(closed) <= set(visible) <= keys and len(keys) == num(q, "n"), k)
        near(len(closed), q["confirmed"], k)
        near(len(visible), q["visible"], k)
        a = list(visible.values())
        near(sum(num(r, "revisions") > 0 for r in a), q["revised"], k)
        near(
            sum(num(r, "revisions") > 0 for r in closed.values()),
            q["revised_after_confirmation"],
            k,
        )
        near(sum(num(r, "live_rule") != 0 for r in a), q["triggered"], k)
        near(sum(num(r, "final_rule") != 0 for r in a), q["settled_signal"], k)
        near(
            sum(num(r, "live_rule") != num(r, "final_rule") for r in a), q["differs"], k
        )
        delta = sorted(abs(val(r, "average_delta_bp")) for r in a)
        for field, cut in [("median_bp", 0.5), ("p95_bp", 0.95), ("max_bp", 1)]:
            j = (len(delta) - 1) * cut
            pos = int(j)
            near(
                q[field], delta[pos] + (delta[math.ceil(j)] - delta[pos]) * (j - pos), k
            )
        for cap in (1, 5):
            near(q["over_" + str(cap)], sum(x > cap for x in delta), k)
    COUNT["premium_error_cases"] += len(check)


def premium_extra():
    probes = {num(p, "recv"): p for p in rows("premium_sync")}
    baseline = unique("premium_requests", "boundary symbol offset")
    start = (date(2026, 12, 29) - date(1970, 1, 1)).days * 86400000 + (
        18 * 60 + 15
    ) * 60000
    symbols = ["HYPEUSDT", "WLDUSDT", "QNTUSDT", "BTCUSDT", "ETHUSDT"]
    times = list(range(start, start + 22 * 300000, 300000))
    data = unique("premium_extra_requests", "boundary symbol offset")
    received = sum(num(r, "requests") for r in rows("premium_extra_capture", "sources"))
    original = {k for k in baseline if int(k[0]) in times}
    require(
        original <= data.keys() and len(data) == len(original) + received,
        "additional receipts",
    )
    by = defaultdict(list)
    for k, r in data.items():
        t, s, dt = int(k[0]), k[1], int(k[2])
        i = num(r, "interval")
        require(t in times and s in symbols and i in (1, 5), k)
        if k in original:
            require(i == 5 and all(r[a] == v for a, v in baseline[k].items()), k)
        else:
            require(
                dt
                in (
                    (3000, 13000, 24000, 38000, 54000, 72000)
                    if i == 1
                    else (16000, 30000, 45000)
                ),
                k,
            )
        probe = max(u for u in probes if u <= num(r, "sent"))
        require(
            probe == num(r, "calibrated")
            and num(r, "recv") >= num(r, "sent") >= t + dt,
            k,
        )
        near(r["delay"], num(r, "recv") - t + val(probes[probe], "offset"), k)
        near(r["uncertainty"], probes[probe]["uncertainty"], k)
        require(
            0 <= num(r, "recognized") <= num(r, "visible") == int(num(r, "seen") == 3)
            and 0 <= num(r, "revisions") <= num(r, "seen") <= 3,
            k,
        )
        by[i, t, s].append(r)
    totals = unique("premium_extra", "group interval lag outbound")
    require(len(totals) == 60, "supplementary deadlines")
    for k, r in totals.items():
        label, i, lag, out = k
        cut = int(lag) - int(out)
        group = {"ranks": symbols[:3], "major": symbols[3:], "all": symbols}[label]
        c = Counter()
        for t in times:
            for s in group:
                g = sorted(by[int(i), t, s], key=lambda z: num(z, "recv"))
                c["n"] += 1
                c["attempts"] += len(g)
                c["errors"] += sum(z["status"] != "ok" for z in g)
                known = [z for z in g if num(z, "recognized") and val(z, "delay") >= 0]
                c["first_n"] += bool(known)
                c["lower"] += any(
                    total(z, "delay uncertainty") <= cut
                    and val(z, "delay") >= val(z, "uncertainty")
                    for z in known
                )
                c["upper"] += any(
                    val(z, "delay") - val(z, "uncertainty") <= cut for z in known
                )
                for typ in ("recognized", "visible"):
                    matched = [
                        z for z in g if num(z, typ) and 0 <= val(z, "delay") <= cut
                    ]
                    if not matched:
                        continue
                    u = matched[-1]
                    c[typ] += 1
                    c[typ + "_switch"] += num(u, "live_rule") != num(u, "final_rule")
                    c[typ + "_triggers"] += num(u, "live_rule") != 0
                    c["revised" if typ == "recognized" else "visible_revised"] += (
                        num(u, "revisions") > 0
                    )
        for metric in (
            "n attempts errors first_n lower upper visible recognized visible_switch recognized_switch visible_triggers recognized_triggers revised visible_revised"
        ).split():
            near(r[metric], c[metric], (k, metric))
    COUNT["premium_extra_polls"] += received


def legacy_repeats():
    x = unique("legacy_clusters", "period group rule scope")
    rules = unique("legacy_arrival_rules", "group rule delay_ms")
    for k, r in x.items():
        near(r["entries"], total(r, "incomplete fills"), k)
        require(
            num(r, "signals") >= num(r, "entries")
            and num(r, "fills") >= num(r, "dates"),
            k,
        )
        if num(r, "fills"):
            near(r["total_bp"], num(r, "fills") * val(r, "mean_bp"), k)
            if num(r, "rest_n"):
                near(
                    r["total_bp"],
                    num(r, "rest_n") * val(r, "rest_mean") + val(r, "max_day_bp"),
                    k,
                )
        if k[0] == "whole":
            ref = rules[k[1], k[2], "2000"]
            near(r["signals"], ref["signals"], k)
            if k[-1] in ("common", "own"):
                near(r["fills"], ref["common" if k[-1] == "common" else "both"], k)
                if num(r, "fills"):
                    near(r["mean_bp"], ref["net_" + k[-1]], k)
            else:
                require(num(r, "fills") <= num(ref, "both"), k)
    COUNT["legacy_clusters"] += len(x)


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
    if include("stake_performance"):
        labels = "symbol rule period budget"
        sizes = account("stake", labels, count=464)
        hashes = unique("stake_accounting", labels + " scenario")
        for coin in ("btc", "eth"):
            base = {}
            for suffix in ("", "_extra"):
                base.update(
                    unique(coin + suffix + "_accounting", "rule period scenario")
                )
            for k, row in sizes.items():
                sym, rule, period, pct, s = k
                if not sym.startswith(coin.upper()):
                    continue
                require(pct in ("25", "75"), k)
                if pct == "25":
                    require(
                        s == "standard"
                        and hashes[k]["movement_hash"]
                        == base[rule, period, s]["movement_hash"],
                        k,
                    )
                require(
                    val(row, "ordered") <= val(row, "desired_before_liquidity") + 1e-5,
                    k,
                )
                near(
                    row["fee"],
                    val(row, "turnover") * (0 if s == "gross" else 0.0005),
                    k,
                )
                require(
                    (num(row, "buffer_cross_days") > 0)
                    == (val(row, "min_buffer") <= 0),
                    k,
                )
    if include("chart_performance"):
        chart = account("chart", "symbol tf capped period", count=120)
        ledger = unique("chart_accounting", "symbol tf capped period scenario")
        for coin in ("btc", "eth"):
            base = unique(coin + "_extra_accounting", "rule period scenario")
            for k, row in chart.items():
                symbol, tf, cap, p, s = k
                if symbol.startswith(coin.upper()) and (tf, cap) == ("15", "1"):
                    require(
                        ledger[k]["movement_hash"]
                        == base["PIVOT_VW", p, s]["movement_hash"],
                        k,
                    )
                if cap == "0":
                    near(row["out_time"], 0, k)
    if include("orb_performance"):
        account("orb", "asset venue window period")
        bybit_days()
    if include("promo_performance"):
        data = account("promo", "asset rule period", "calendar", count=1760)
        summaries = unique("promo_snapshot", "asset rule period")
        require(len(summaries) == 176, "promo snapshot")
        for k, r in data.items():
            row = summaries[k[:-1]]
            if k[-1] == "calendar":
                for c in (
                    "final",
                    "fee",
                    "turnover",
                    "days",
                    "trades",
                    "stress",
                    "outside_top5",
                ):
                    near(row[c], r[c], (k, c))
            near(row["stress_total" if k[-1] == "stress" else k[-1]], r["total"], k)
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
        clock_check()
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
        local_links()
        source_rules()
        old_paths()
        for label in ("alts", "cascade_alt", "open_peers"):
            multiple(label)
        other_books()
        venue()
        if include("maker_days"):
            queue()
        if include("book_days"):
            quote_sources()
            legacy_repeats()
        if include("rank_performance"):
            rank_daily()
        if include("rank_second_performance"):
            rank_seconds()
        if include("rank_checks"):
            rank_challenges()
        if include("rank_budget_performance"):
            rank_budget()
        if include("rank_margin"):
            rank_margin()
        if include("rank_launch_5_performance"):
            launch = launch_ledgers()
            if include("rank_launch_tests"):
                launch_family(launch)
        if include("rank_dec_performance"):
            rank_dec()
        if include("rank_family_bands"):
            rank_family()
        if include("rank_month"):
            monthly_locate()
        if include("rank_agg_month"):
            monthly_locate(True)
        if include("rank_gap_performance"):
            quote_holes()
        if include("funding_shift"):
            funding_times()
        if include("rank_shift"):
            funding_times(True)
        if include("premium_visibility"):
            premium_time()
        if include("premium_minute_signals"):
            premium_archive()
        if include("premium_grid_performance"):
            premium_grid()
        if include("premium_extra"):
            premium_extra()
        if include("premium_errors"):
            premium_error_check()
        if include("macro_performance"):
            macro_check()
        if include("paired_orders"):
            quote_orders()
        if include("grid_quotes"):
            grid_quotes()
        for when in ("history", "field"):
            if include("snapshot_" + when):
                snapshot_check(when)
        if include("grid_performance"):
            grid_check()
        standard_groups()
        if include("pressure_dec_performance"):
            pressure_december()
        if include("target_bounds"):
            target_check()
        if include("pressure_performance"):
            pressure_check()
        intersections()
        if include("strategy_index"):
            index_crosscheck()
        for where in ("history", "field"):
            if include("byforce_" + where):
                byforce_check(where)
        if include("arrival_paired"):
            receipt_check()
        if include("candidate_performance"):
            candidate_check()
        if include("through_performance"):
            through_check()
        if include("uncertainty_whole"):
            pivot_check()
        if include("choice_performance"):
            choices()
        if include("first_results"):
            speeds()
        if include("first_cash_results"):
            first_ledgers()
        if include("first_crash"):
            crash_details()
        if include("repair_performance"):
            corrections()
        if include("field_bars"):
            realtime()
        if include("pulse"):
            cross_venue()
        if include("pulse_ages"):
            pulse_timestamps()
        if include("timing_guard"):
            timing_guard()
        if include("snapshot_field_tail"):
            event_concentration()
        if include("observed_performance"):
            observed()
        if include("observed_missed"):
            observed_missing()
        if include("public_role_costs"):
            public_costs()
        if include("public_half"):
            public_followup()
        if include("fee_window"):
            commission_history()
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
