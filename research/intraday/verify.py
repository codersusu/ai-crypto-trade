"""Verify published intraday results offline, with Python's standard library only.

Run unmodified. '--seal' is a maintainer step after a full rebuild, not needed
to verify a checkout. This verifies consistency, not original feed completeness.
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timedelta
import gzip
from hashlib import sha256
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
SEAL = HERE / "SHA256SUMS"
FILES = ("py", "cpp", "md", "txt", "in")
FROZEN = (
    "../../results/round9/admissions.csv.gz",
    "../data9/public9.npz",
    "../../results/round7/perp_changes.csv",
    "../../results/round7/listing_checks.csv",
    "../../results/round7/interior_gaps.csv",
    "../data7/download_index.csv.gz",
    "../data9/trade_review.csv",
    "../data9/conflict_sources.csv",
)
PLAN = "e940810f3ca7d171f3df4ee4f03017e5727a1bfa757781b994fc56310eeea87c"
RULES = (
    "LIQ FLOW ABSORB DROP BUILD OI_CTRL MOM REV SHOCK DISLOC LAG FUND BASIS ML".split()
)
HOLD = {n: 60 for n in RULES}
HOLD.update(LAG=15, BASIS=240)
SCENARIOS = "base fee_only joint thin pay_only zero late outage terminal spec direct idealized disputed".split()
PERIODS = ("whole", "validation", "late")
FIRST = date(2021, 1, 1)
LAST = date(2026, 11, 30)
LATE = date(2025, 1, 1)
VALID = date(2024, 1, 1)
OI = date(2021, 12, 1)
DAY = timedelta(days=1)


def require(value, context):
    if not value:
        raise ValueError(f"Failed: {context}")


def near(x, y, context, tol=3e-6):
    require(
        math.isclose(float(x), float(y), rel_tol=3e-9, abs_tol=tol), (context, x, y)
    )


def rows(name, folder="tables"):
    path = HERE / folder / name
    fn = gzip.open if name.endswith(".gz") else open
    with fn(path, "rt", encoding="utf-8", newline="") as src:
        yield from csv.DictReader(src)


def published():
    return sorted(
        [str(p.relative_to(HERE)) for ext in FILES for p in HERE.glob(f"*.{ext}")]
        + [
            str(p.relative_to(HERE))
            for k in ("tables", "sources")
            for p in (HERE / k).iterdir()
            if p.is_file()
        ]
        + list(FROZEN)
    )


def hashes(seal=False):
    require(
        sha256((HERE / "PROTOCOL.md").read_bytes()[:16636]).hexdigest() == PLAN,
        "pre-registration changed",
    )
    result = {
        name: sha256((HERE / name).read_bytes()).hexdigest() for name in published()
    }
    if seal:
        SEAL.write_text("".join(f"{h}  {s}\n" for s, h in result.items()))
    else:
        original = {
            s: h
            for h, s in (line.split("  ", 1) for line in SEAL.read_text().splitlines())
        }
        # A local researcher's extra scripts do not affect integrity, but
        # require a hash for every file that defines or displays results.
        for s, h in original.items():
            require(result.get(s) == h, ("checksum", s))
        for s in result:
            if s.startswith(("tables/", "sources/")):
                require(s in original, ("unsealed", s))
    return len(result)


def beginning(rule):
    if rule == "ML":
        return VALID
    if rule in ("DROP", "BUILD", "OI_CTRL"):
        return OI
    return FIRST


def window(rule, label):
    return {
        "whole": (beginning(rule), LAST),
        "late": (LATE, LAST),
        "validation": (VALID, LATE - DAY),
    }[label]


def check_summary(names):
    cases = {}
    for rec in rows("scenarios.csv"):
        n, p, scenario = key = rec["rule"], rec["period"], rec["scenario"]
        if n not in names:
            continue
        require(key not in cases, key)
        first, last = window(n, p)
        days = (last - first).days + 1
        require(rec["start"] == str(first) and rec["end"] == str(last), key)
        near(rec["days"], days, key)
        end = float(rec["final"])
        near((end / 1000) ** (365 / days) - 1, rec["cagr"], key)
        cost = {"fee_only": 5, "joint": 24, "idealized": 0}.get(scenario, 12)
        near(rec["friction"], float(rec["turnover"]) * cost / 10000, key)
        near(
            1000
            + float(rec["price"])
            + float(rec["receipts"])
            - float(rec["payments"])
            - float(rec["penalty"])
            - float(rec["friction"]),
            end,
            key,
        )
        near(float(rec["long_count"]) + float(rec["short_count"]), rec["entries"], key)
        near(float(rec["closed"]) + float(rec["forced"]), rec["entries"], key)
        require(
            float(rec["entries"]) <= float(rec["submitted"]) <= float(rec["requested"]),
            key,
        )
        if scenario == "zero":
            near(float(rec["receipts"]) + float(rec["payments"]), 0, key)
        if scenario == "pay_only":
            near(rec["receipts"], 0, key)
        cases[key] = rec
    expected = {
        (n, p, s)
        for n in names
        for p in PERIODS
        for s in (SCENARIOS if p != "validation" else ["base", "joint"])
    }
    require(set(cases) == expected, "scenario matrix")
    return cases


def check_fill_cash(rec):
    """Reconstruct a fully closed trade without an exit VWAP or order log."""
    gross = float(rec["entry_usdt"])
    turnover = float(rec["turnover"])
    qty = float(rec["qty"])
    tag = rec["symbol"], rec["start"]
    require(math.isfinite(qty) and qty != 0 and turnover > gross > 0, tag)
    cost = turnover * 0.0012
    near(rec["cost"], cost, ("trade cost", tag), 1e-7)
    # Exit notional sums all partial fills. A short earns entry minus exit.
    price = (turnover - 2 * gross) * (1 if qty > 0 else -1)
    near(rec["net"], price + float(rec["fund"]) - cost, ("trade net", tag), 1e-7)


def check_inventory(trips, key):
    """Reconstruct open slots until the last fill, independently of daily totals."""
    first, last = window(*key)
    lo, hi = (first - FIRST).days * 1440, (last + DAY - FIRST).days * 1440
    previous = {}
    live = []
    peaks = Counter()
    gap = math.inf
    for start, end, symbol, side in sorted(trips):
        require(lo <= start < end < hi and side in (-1, 1), ("holding", key, symbol))
        if symbol in previous:
            closed, direction = previous[symbol]
            require(closed <= start, ("overlap", key, symbol, start))
            require(
                closed < start or side == direction, ("instant reversal", key, symbol)
            )
            gap = min(gap, start - closed)
        previous[symbol] = end, side
        # Exits take precedence over new entries in the same minute.
        live = [(t, s) for t, s in live if t > start]
        live.append((end, side))
        used = sum(s == side for _, s in live)
        require(used <= 4, ("side slots", key, side, start))
        peaks[side] = max(peaks[side], used)
    return gap, peaks[1], peaks[-1]


def check_path(cases):
    stats = {}
    econ = {(r["rule"], r["period"]): r for r in rows("economics.csv")}
    adjustments = defaultdict(Counter)
    entries = Counter()
    for rec in rows("daily.csv.gz"):
        key = rec["rule"], rec["period"]
        first, last = window(*key)
        d = date.fromisoformat(rec["date"])
        q = stats.setdefault(key, dict(n=0, nav=1000.0, peak=1000.0, dd=0.0, minima={}))
        require(d == first + timedelta(days=q["n"]), ("calendar", key, d))
        value = float(rec["nav"])
        require(value > 0, key)
        near(
            value,
            q["nav"]
            + float(rec["price"])
            + float(rec["receipts"])
            - float(rec["payments"])
            - float(rec["friction"])
            - float(rec["penalty"]),
            ("daily cash", key, d),
        )
        for threshold in (0, 50, 100):
            bp = econ[key][f"extra_{threshold}_bp"]
            if bp:
                factor = (value + float(rec["turnover"]) * float(bp) * 1e-4) / q["nav"]
                adjustments[key][threshold] += math.log(factor)
        q["n"] += 1
        q["nav"] = value
        q["peak"] = max(q["peak"], value)
        q["dd"] = max(q["dd"], 1 - value / q["peak"])
        for field in (
            "opened",
            "closed",
            "price",
            "friction",
            "fee",
            "receipts",
            "payments",
            "turnover",
            "penalty",
            "forced",
            "shortfall",
            "partial_exit",
            "funding_events",
        ):
            q[field] = q.get(field, 0.0) + float(rec[field])
        for field in ("worst_margin", "worst_two", "worst_all", "worst_one"):
            q["minima"][field] = min(q["minima"].get(field, 1.0), float(rec[field]))
        near(rec["fee"], float(rec["turnover"]) * 0.0005, (key, d))
        near(rec["friction"], float(rec["turnover"]) * 0.0012, (key, d))
        require(float(rec["open_end"]) <= 8, key)
        near(q["opened"] - q["closed"] - q["forced"], rec["open_end"], key)
        if float(rec["opened"]):
            entries[key, d] = int(float(rec["opened"]))
    require(set(stats) == {(n, p) for n in RULES for p in PERIODS}, "account paths")
    n_days = 0
    for pair, q in stats.items():
        rec = cases[pair + ("base",)]
        for threshold in (0, 50, 100):
            gap = econ[pair][f"extra_{threshold}_bp"]
            if not gap:
                require(float(rec["turnover"]) == 0, pair)
                continue
            require(float(gap) >= 0, pair)
            near(
                math.expm1(adjustments[pair][threshold] * 365 / q["n"]),
                max(float(rec["cagr"]), threshold / 100),
                (pair, threshold),
            )
        for field in (
            "opened",
            "n",
            "nav",
            "dd",
            "closed",
            "price",
            "friction",
            "fee",
            "receipts",
            "payments",
            "turnover",
            "penalty",
            "forced",
            "shortfall",
            "partial_exit",
            "funding_events",
        ):
            col = {
                "n": "days",
                "nav": "final",
                "dd": "drawdown",
                "opened": "entries",
            }.get(field, field)
            near(q[field], rec[col], (pair, col))
        for field, col in zip(
            ("worst_margin", "worst_two", "worst_all", "worst_one"),
            ("min_margin", "two_min", "all_min", "one_min"),
        ):
            near(q["minima"][field], rec[col], (pair, field))
        n_days += q["n"]
    agg = defaultdict(Counter)
    inventory = defaultdict(list)
    count = 0
    schedule = {rec["symbol"]: rec for rec in rows("closures.csv", "sources")}
    epoch = datetime.combine(FIRST, datetime.min.time())
    for rec in rows("trades.csv.gz"):
        key = rec["rule"], rec["period"]
        start, end = int(rec["start"]), int(rec["end"])
        d = FIRST + timedelta(days=start // 1440)
        require(
            start % 15 == 2 and end >= start and end - start == int(rec["hold"]),
            ("trade", key, start),
        )
        notice = schedule.get(rec["symbol"])
        if notice:
            known = datetime.fromisoformat(notice["eligible_from"])
            expiry = datetime.fromisoformat(notice["settlement"])
            cutoff = datetime.fromisoformat(
                notice["restrict_from"] or notice["settlement"]
            )
            action = epoch + timedelta(minutes=start)
            decision = action - timedelta(minutes=2)
            stop = epoch + timedelta(minutes=end)
            require(
                action < cutoff
                and (stop < expiry or (stop == expiry and rec["terminal"] == "True")),
                ("entry/settlement restriction", key, start),
            )
            if decision >= known:
                require(
                    decision + timedelta(minutes=7 + HOLD[key[0]]) < cutoff,
                    ("known closure", key, start),
                )
        if rec["terminal"] != "True":
            require(end - start >= HOLD[key[0]], ("early exit", key, start))
            check_fill_cash(rec)
        qty = float(rec["qty"])
        require(math.isfinite(qty) and qty != 0, ("trade quantity", key, start))
        inventory[key].append((start, end, rec["symbol"], 1 if qty > 0 else -1))
        entries[key, d] -= 1
        gross = float(rec["entry_usdt"])
        near(gross, abs(float(rec["entry_px"]) * float(rec["qty"])), (key, start))
        near(rec["net_bp"], 10000 * float(rec["net"]) / gross, (key, start), 2e-5)
        for k in (
            "entry_usdt",
            "net",
            "cost",
            "fund",
            "turnover",
            "shortfall",
            "log_contribution",
        ):
            agg[key][k] += float(rec[k])
        agg[key]["terminal"] += int(rec["terminal"] == "True")
        count += 1
    require(all(v == 0 for v in entries.values()), "daily and round-trip entry counts")
    limits = [check_inventory(trips, key) for key, trips in inventory.items()]
    gaps, longs, shorts = zip(*limits)
    print(
        f"Recreated inventory from {count} trades. Peak longs {max(longs)}, "
        f"peak shorts {max(shorts)}, shortest same-contract gap {min(gaps)} min."
    )
    for pair, q in stats.items():
        a = agg[pair]
        near(q["nav"] - 1000, a["net"], pair)
        near(q["friction"] + q["penalty"], a["cost"], pair)
        near(q["receipts"] - q["payments"], a["fund"], pair)
        near(q["turnover"], a["turnover"], pair)
        near(q["shortfall"], a["shortfall"], pair)
        near(q["forced"], a["terminal"], pair)
        near(math.log(q["nav"] / 1000), a["log_contribution"], pair, 1e-8)
        if a["entry_usdt"]:
            near(
                a["net"] / a["entry_usdt"] * 1e4,
                cases[pair + ("base",)]["net_bp"],
                pair,
            )
    return n_days, count


def restarts(names):
    observed = defaultdict(dict)
    for rec in rows("restarts.csv"):
        n = rec["rule"]
        if n not in names:
            continue
        d = date.fromisoformat(rec["start"])
        last = date.fromisoformat(rec["end"])
        require(d not in observed[n] and last == d + 719 * DAY, ("restart", n, d))
        annual = (float(rec["final"]) / 1000) ** (365 / 720) - 1
        near(annual, rec["cagr"], (n, d))
        observed[n][d] = annual
    for n in names:
        start = beginning(n)
        valid = {
            start + i * DAY
            for i in range((LAST - start).days + 1 - 719)
            if (start + i * DAY).day == 1
        }
        require(set(observed[n]) == valid, ("restart calendar", n))
    return observed


def outcomes(cases, resets):
    flags = {x["rule"]: x for x in rows("decision.csv")}
    require(set(flags) == set(RULES), "decisions")
    for n, r in flags.items():
        q = list(resets[n].values())
        for col, p, s in [
            ("full_cagr", "whole", "base"),
            ("late", "late", "base"),
            ("validation", "validation", "base"),
            ("late_joint", "late", "joint"),
        ]:
            near(r[col], cases[n, p, s]["cagr"], (n, col))
        near(r["restart_median"], statistics.median(q), n)
        near(r["restart_positive"], sum(x > 0 for x in q), n)
        near(r["restart_hits"], sum(x >= 0.5 for x in q), n)
        require(
            (r["positive_both"] == "True")
            == bool(float(r["validation"]) > 0 and float(r["late"]) > 0),
            n,
        )
        require(
            (r["target_50"] == "True")
            == bool(
                min(float(r[k]) for k in ("full_cagr", "late", "restart_median")) >= 0.5
            ),
            n,
        )
        gate = all(
            r[k] == "True"
            for k in (
                "target_50",
                "positive_both",
                "joint_positive",
                "drawdown_ok",
                "stresses_ok",
                "concentration_ok",
            )
        )
        require((r["numerical_gates"] == "True") == gate, n)
    block = set()
    for rec in rows("intervals.csv"):
        n, p = rec["rule"], rec["period"]
        if rec["metric"] == "account_cagr":
            key = (n, p, int(rec["block"]))
            block.add(key)
            near(rec["point"], cases[n, p, "base"]["cagr"], key)
            require(
                float(rec["simultaneous_low"])
                <= float(rec["point"])
                <= float(rec["simultaneous_high"]),
                key,
            )
            require(int(rec["draws"]) == 5000 and int(rec["family"]) == len(RULES), key)
    require(len(block) == len(RULES) * 6, "daily intervals")
    return sum(x["numerical_gates"] == "True" for x in flags.values())


def check_extensions(cases):
    """Check all independent executions and the listing split against the ledger."""
    variants = ("base", "buffered", "strict_fill")
    clocks = set()
    for rec in rows("order_clocks.csv"):
        n, p, v = key = rec["rule"], rec["period"], rec["version"]
        require(key not in clocks, key)
        clocks.add(key)
        ref = cases[n, p, "base"]
        near(rec["days"], ref["days"], key)
        near(rec["friction"], float(rec["turnover"]) * 0.0012, key)
        near(
            (float(rec["final"]) / 1000) ** (365 / int(rec["days"])) - 1,
            rec["cagr"],
            key,
        )
        if v != "base":
            continue
        for field in (
            "entries",
            "requested",
            "submitted",
            "forced",
            "turnover",
            "friction",
            "final",
            "cagr",
            "drawdown",
        ):
            near(rec[field], ref[field], (key, field))
        near(rec["funding"], float(ref["receipts"]) - float(ref["payments"]), key)
        for field in ("daily_error", "event_error"):
            near(rec[field], 0, (key, field), 2e-7)
    require(
        clocks == {(n, p, v) for n in RULES for p in PERIODS for v in variants},
        "clock variants",
    )
    split = defaultdict(Counter)
    for rec in rows("listing_exposure.csv"):
        key = rec["rule"], rec["period"]
        require(
            0
            <= int(rec["outside_at_exit"])
            <= int(rec["cross_day"])
            <= int(rec["entries"]),
            key,
        )
        for field in (
            "entries",
            "terminal",
            "net",
            "fund",
            "frictions",
            "execution_loss",
            "share_of_entries",
        ):
            split[key][field] += float(rec[field])
    for n in RULES:
        for p in PERIODS:
            key = n, p
            ref = cases[n, p, "base"]
            ag = split[key]
            near(ag["share_of_entries"], int(float(ref["entries"]) > 0), key)
            near(ag["entries"], ref["entries"], key)
            near(ag["terminal"], ref["forced"], key)
            near(ag["net"], float(ref["final"]) - 1000, key)
            near(ag["fund"], float(ref["receipts"]) - float(ref["payments"]), key)
            near(ag["frictions"], float(ref["friction"]) + float(ref["penalty"]), key)
            near(ag["execution_loss"], ref["shortfall"], key)
    return len(clocks)


def check_event_windows():
    """Rebuild day and observation averages, including missing events and embargoes."""
    observations = {}
    sides = ("both", "long", "short")
    periods = PERIODS + ("early",)
    names = RULES + ["IRON"]
    groups = {(n, p, h) for n in names for p in periods for h in (15, 60, 240)}
    for rec in rows("events.csv"):
        k = rec["rule"], rec["period"], int(rec["hold"]), rec["side"]
        require(k not in observations, k)
        observations[k] = rec
        near(int(rec["n"]) + int(rec["crosses_end"]), rec["before_boundary"], k)
        near(
            int(rec["notice_blocked"]) + int(rec["before_boundary"]),
            rec["raw_signals"],
            k,
        )
        require(0 <= int(rec["days"]) <= int(rec["valid"]) <= int(rec["n"]), k)
        if int(rec["valid"]):
            near(
                float(rec["price_bp"]) + float(rec["fund_bp"]) - float(rec["fees_bp"]),
                rec["net_bp"],
                k,
            )
            require(
                float(rec["worst_day"])
                <= float(rec["day_bp"])
                <= float(rec["best_day"]),
                k,
            )
    require(
        set(observations) == {k + (side,) for k in groups for side in sides},
        "event grid",
    )
    for k in groups:
        a, b, c = (observations[k + (side,)] for side in sides)
        for field in (
            "n",
            "valid",
            "before_boundary",
            "crosses_end",
            "notice_blocked",
            "raw_signals",
        ):
            near(int(b[field]) + int(c[field]), a[field], (k, field))
        near(
            a["raw_signals"],
            observations[k[:2] + (60, "both")]["raw_signals"],
            k,
        )
    by_day = defaultdict(dict)
    for rec in rows("event_days.csv.gz"):
        n, p = key = rec["rule"], rec["period"]
        d = date.fromisoformat(rec["date"])
        lo, hi = (
            (FIRST, VALID - DAY)
            if p == "early"
            else window("LIQ" if n == "IRON" else n, p)
        )
        require(lo <= d <= hi and d not in by_day[key], (key, d))
        require(int(rec["n"]) > 0, (key, d))
        by_day[key][d] = rec
    values = {}
    for n in names:
        for p in periods:
            key = n, p
            q = observations[n, p, HOLD.get(n, 60), "both"]
            a = list(by_day[key].values())
            near(len(a), q["days"], key)
            size = sum(int(r["n"]) for r in a)
            near(size, q["valid"], key)
            if not a:
                continue
            for field in ("net", "first", "fund", "price"):
                avg = math.fsum(float(r[field]) * int(r["n"]) for r in a) / size
                near(avg, q[field + "_bp"], (key, field))
            for field in ("first", "net"):
                values[n, p, "event_" + field + "_bp"] = statistics.mean(
                    float(r[field]) for r in a
                )
            near(values[n, p, "event_net_bp"], q["day_bp"], key)
    # Reconstruct the sampling calendar from the decision dates.
    grouped = defaultdict(list)
    for x in rows("event_days.csv.gz"):
        if x["rule"] != "LIQ":
            continue
        d = date.fromisoformat(x["date"])
        require(d.day in (1, 2), ("uncovered liquidation date", d))
        grouped[x["period"], d.replace(day=1)].append((d.day, x))
    seen = Counter()
    for x in rows("liquidation_windows.csv"):
        key = x["period"], date.fromisoformat(x["file_day"])
        seen[key[0]] += 1
        members = grouped.pop(key)
        total = sum(int(t["n"]) for _, t in members)
        require(total == int(x["n"]) > 0, key)
        near(x["next_day"], sum(int(t["n"]) for d, t in members if d == 2), key)
        for k in ("first", "price", "fund", "net"):
            near(
                x[k + "_bp"],
                sum(float(t[k]) * int(t["n"]) for _, t in members) / total,
                key,
            )
    require(
        not grouped and seen == Counter(whole=71, early=36, validation=12, late=23),
        seen,
    )

    tested = set()
    for rec in rows("intervals.csv"):
        if rec["metric"] == "account_cagr":
            continue
        k = rec["rule"], rec["period"], rec["metric"]
        near(values[k], rec["point"], k)
        near(len(by_day[k[:2]]), rec["observations"], k)
        tested.add(k + (int(rec["block"]),))
    require(
        tested
        == {
            k + (b,)
            for k in values
            if k[0] in RULES and k[1] in PERIODS
            for b in (30, 90)
        },
        "event intervals",
    )
    return len(observations)


def check_identity(traces):
    # Check metadata only. The trading account never touches these classifications.
    catalog = {x["symbol"]: x for x in rows("catalog_pairs.csv", "sources")}
    require(len(catalog) == 948, "observed product addresses")
    old = {
        x["symbol"] + "USDT": x["onboard"]
        for x in rows("listing_checks.csv", "../../results/round7")
    }
    for name in ("rank_collisions.csv", "membership_collisions.csv"):
        collisions = list(rows(name))
        require(len(collisions) == 15, name)
        for x in collisions:
            meta = catalog[x["pair"]]
            require(meta["frozen"] == "0" and "EQUITY" in meta["current_type"], x)
            require(int(x["distinct_ms"]) >= 2 and int(x["distinct_rates"]) >= 2, x)
            require(int(x["first_ms"]) // 3600000 == int(x["last_ms"]) // 3600000, x)
    sample = defaultdict(list)
    for x in rows("rank_boundary.csv.gz"):
        addr = x["pair"]
        require(x["in_old_data"] == catalog[addr]["frozen"], addr)
        require(x["snapshot_type"] == catalog[addr]["current_type"], addr)
        if x["in_old_data"] == "0":
            require(
                x["snapshot_type"]
                in {"EQUITY", "HK_EQUITY", "KR_EQUITY", "INDEX", "COMMODITY"},
                addr,
            )
            continue
        if int(x["settlement_days"]) == 7:
            require(float(x["daily_median"]) >= float(x["cutoff"]), addr)
            sig = date.fromisoformat(x["signal"])
            require(sig + 2 * DAY == date.fromisoformat(x["execution"]), addr)
            sample[x["method"], addr].append(sig)
    for x in rows("rank_identity.csv"):
        addr = x["pair"]
        dates = sample.pop((x["method"], addr))
        require(
            x["public_onboard"]
            == x["previous_onboard"]
            == old[addr]
            == catalog[addr]["snapshot_onboard_utc"],
            addr,
        )
        require(x["restart_observed"] == x["distinct_identities"] == "True", addr)
        start = datetime.fromisoformat(x["public_onboard"]).date()
        require(
            start - date.fromisoformat(x["last_positive_before"])
            == DAY * (1 + int(x["zero_days"])),
            addr,
        )
        days = [(d - start).days + 1 for d in dates]
        require(0 < min(days) == int(x["min_days_since_listing"]), addr)
        require(max(days) == int(x["max_days_since_listing"]) < 90, addr)
        require(
            len(dates) == int(x["possible"]) == int(x["under_90_verified"])
            and int(x["unexplained"]) == 0,
            addr,
        )
    require(not sample, "all crypto boundary checks explained")
    for x in traces:
        require(x["days_confirmed"] == x["days_after_identity_check"], x)
        if x["method"] == "prints":
            require(
                int(x["all_conditions"]) == int(x["admissions"])
                and not int(x["inversions"]),
                x,
            )


def check_lineage(cases):
    """Match the raw first-pass failures to the blacklist test and later traces."""
    total = sum(int(x["admitted"]) for x in rows("membership.csv"))
    confirmed = sum(int(x["confirmed"]) for x in rows("membership.csv"))
    failures = list(rows("membership_flags.csv.gz"))
    disputed = {date.fromisoformat(x["execution"]) for x in failures}
    require(total == 77760 and total - confirmed == len(failures), "raw daily checks")
    require(
        len(disputed) == 405 and all(row["confirmed"] == "False" for row in failures),
        "disputed dates",
    )
    cases_read = set()
    for rec in rows("admission_blackout.csv"):
        n, p = key = rec["rule"], rec["period"]
        require(key not in cases_read, key)
        cases_read.add(key)
        ref = cases[n, p, "base"]
        a, b = window(n, p)
        near(sum(a <= d <= b for d in disputed), rec["suppressed_days"], key)
        near(rec["original"], ref["cagr"], key)
        near(rec["original_entries"], ref["entries"], key)
        near(
            (float(rec["final"]) / 1000) ** (365 / int(rec["days"])) - 1,
            rec["cagr"],
            key,
        )
    require(cases_read == {(n, p) for n in RULES for p in PERIODS}, "blackout matrix")
    traces = list(rows("rank_trace.csv"))
    check_identity(traces)
    missing = Counter(x["method"] for x in rows("rank_unresolved.csv.gz"))
    for m in ("api_zip", "prints"):
        g = [x for x in traces if x["method"] == m]
        require(sum(int(x["admissions"]) for x in g) == total, m)
        require(sum(int(x["all_conditions"]) for x in g) + missing[m] == total, m)
        require(sum(int(x["days"]) for x in g) == 2160, m)
        for x in g:
            require(
                0
                <= int(x["days_same_boundary"])
                <= int(x["days_confirmed"])
                <= int(x["days"]),
                x,
            )
    ref = {}
    for x in rows("admission_prints.csv.gz", "sources"):
        key = x["day"], x["pair"]
        require(key not in ref and len(x["sha256"]) == 64 and x["verified"] == "1", key)
        require(int(x["old_match"]) == int(x["sha256"] == x["old_digest"]), key)
        ref[key] = x["kind"]
    require(len(ref) == 1454, "daily retraces")
    for x in rows("admission_amounts.csv.gz"):
        key = x["day"], x["pair"]
        require(
            ref.pop(key) == x["kind"] and 0 <= float(x["buy"]) <= float(x["quote"]), key
        )
    require(not ref, "all retraces have amounts")
    d1 = 0
    for name in (
        "daily_membership.csv.gz",
        "daily_minutes.csv",
        "daily_hours.csv",
        "rank_funding.csv",
    ):
        for x in rows(name, "sources"):
            require(
                x["status"] == "404"
                or (
                    x["status"] == "ok"
                    and x["verified"] == "1"
                    and len(x["sha256"]) == 64
                ),
                name,
            )
            d1 += int(x["kind"] == "d1")
    require(d1 == 23770, d1)
    return total, len(disputed)


def check_positioning():
    by_year = {x["year"]: x for x in rows("positioning.csv")}
    cols = {
        "grids": "decision_slots",
        "both": "both_endpoints",
        "violation": "volume_breach",
        "eligible": "complete",
    }
    sums = Counter()
    for x in rows("positioning_assets.csv"):
        for k in cols:
            sums[x["year"], k] += int(x[k])
    for year, x in by_year.items():
        for k, v in cols.items():
            near(x[v], sums[year, k], (k, year))
        near(int(x["contracts"]) * 288, x["expected"], year)
        near(int(x["contracts"]) * 96, x["decision_slots"], year)
        require(
            int(x["complete"]) + int(x["volume_breach"]) + int(x["no_volume_check"])
            <= int(x["both_endpoints"])
            <= int(x["decision_slots"]),
            year,
        )
    require(sum(int(x["contracts"]) for x in by_year.values()) == 65736, "OI coverage")
    violations = Counter()
    for x in rows("positioning_disputes.csv.gz"):
        year = x["decision_utc"][:4]
        delta = abs(float(x["end_oi"]) - float(x["start_oi"]))
        near(x["absolute_change"], delta, x)
        require(delta > 1.01 * float(x["base_volume"]), x)
        require(float(x["widened_25m"]) + 1e-8 >= float(x["base_volume"]), x)
        violations[year] += 1
    for y, x in by_year.items():
        near(violations[y], x["volume_breach"], y)
    return sum(int(x["complete"]) for x in by_year.values())


def check_quotes():
    """Check queue and IOC totals, including attempts with no fills."""
    batches = {"initial": 24, "additional": 47}
    days = defaultdict(list)
    for x in rows("passive_days.csv"):
        key = x["sample"], x["execution"]
        days[key].append(x)
    results = {}
    for x in rows("passive.csv"):
        n, g, model = k = x["rule"], x["sample"], x["execution"]
        require(k not in results, k)
        results[k] = x
        daily = days[g, model]
        dates = {y["day"] for y in daily}
        require(len(dates) == len(daily) == int(x["days"]) == batches[g], k)
        near(math.fsum(float(y[n]) for y in daily), x["net_usdt"], k)
        near(
            float(x["price"])
            + float(x["funding"])
            - float(x["fee"])
            - float(x["exit_penalty"]),
            x["net_usdt"],
            k,
        )
        near(float(x["mean_day"]) * batches[g], x["net_usdt"], k)
        require(
            0 <= int(x["no_overlap_count"]) <= int(x["fills"]) <= int(x["attempts"]), k
        )
    require(len(results) == 4 * len(RULES), "passive coverage")
    for n in RULES:
        for g in batches:
            a, b = (results[n, g, t] for t in ("queue", "through"))
            near(a["attempts"], b["attempts"], (n, g))
            require(int(a["fills"]) >= int(b["fills"]), (n, g))
    ioc = set()
    for x in rows("arrival.csv"):
        n, g, v = k = x["rule"], x["sample"], float(x["depth"])
        require(k not in ioc and int(x["days"]) == batches[g], k)
        ioc.add(k)
        near(
            sum(
                int(x[f])
                for f in ("blocked", "invalid", "below_min", "unfilled", "fills")
            ),
            x["signals"],
            k,
        )
        near(float(x["quote_exit"]) + float(x["fallback"]), x["exit"], k)
        near(float(x["mean_day"]) * batches[g], x["net"], k)
        near(float(x["same_size_model"]) + float(x["model_difference"]), x["net"], k)
        near(
            0.0005 * (float(x["entry"]) + float(x["quote_exit"]))
            + 0.0012 * float(x["fallback"]),
            x["fee"],
            k,
        )
    require(
        ioc == {(n, g, v) for n in RULES for g in batches for v in (1.0, 0.5)},
        "aggressive coverage",
    )
    return len(ioc) + len(results)


def check_pairs():
    seen = defaultdict(dict)
    for x in rows("paired_days.csv.gz"):
        k = x["case"]
        d = date.fromisoformat(x["date"])
        require(LATE <= d <= LAST and d not in seen[k], (k, d))
        require(FIRST + DAY * int(x["day"]) == d, (k, d))
        near(float(x["selected"]) - float(x["other"]), x["difference"], (k, d))
        seen[k][d] = x
    summary = {x["case"]: x for x in rows("paired.csv") if x["period"] == "late"}
    require(len(seen) == 5 and set(seen) == set(summary), "paired groups")
    metrics = {
        "selected": "net_chosen",
        "other": "net_others",
        "difference": "net_difference_bp",
    }
    for k, g in seen.items():
        near(len(g), summary[k]["matched_days"], k)
        for field, column in metrics.items():
            near(
                statistics.mean(float(x[field]) for x in g.values()),
                summary[k][column],
                (k, column),
            )
    checked = set()
    for x in rows("paired_intervals.csv"):
        k, m, h = key = x["case"], x["metric"], int(x["block"])
        require(key not in checked and x["period"] == "late", key)
        checked.add(key)
        near(len(seen[k]), x["matched_days"], key)
        near(summary[k][metrics[m]], x["point"], key)
        require(int(x["family"]) == 10 and int(x["resamples"]) == 5000, key)
        require(int(x["draws"]) + int(x["missing"]) <= 5000, key)
        require(
            float(x["simultaneous_low"])
            <= float(x["point"])
            <= float(x["simultaneous_high"]),
            key,
        )
    require(
        checked
        == {
            (k, m, b)
            for k in seen
            for m in ("selected", "difference")
            for b in (30, 90)
        },
        "paired intervals",
    )


def check_prices(cases):
    mapped = {
        ("first", 0): "idealized",
        ("adverse", 5): "fee_only",
        ("adverse", 12): "base",
    }
    checked = set()
    for x in rows("price_checks.csv"):
        n, p, ref, f = k = x["rule"], x["period"], x["reference"], int(x["bps"])
        require(k not in checked, k)
        checked.add(k)
        days = int(cases[n, p, "base"]["days"])
        near((float(x["final"]) / 1000) ** (365 / days) - 1, x["cagr"], k)
        near(f * float(x["turnover"]) / 10000, x["friction"], k)
        near(
            1000
            + float(x["price"])
            + float(x["receipts"])
            - float(x["payments"])
            - float(x["penalty"])
            - float(x["friction"]),
            x["final"],
            k,
        )
        scenario = mapped.get((ref, f))
        if (n, p, scenario) in cases:
            for field in (
                "entries",
                "final",
                "friction",
                "drawdown",
                "cagr",
                "shortfall",
            ):
                near(x[field], cases[n, p, scenario][field], (k, field))
    require(
        checked
        == {
            (n, p, r, b)
            for n in RULES
            for p in PERIODS
            for r in ("first", "vwap", "adverse")
            for b in (0, 5, 12)
        },
        "price matrix",
    )
    for x in rows("economics.csv"):
        n, p = k = x["rule"], x["period"]
        ref = cases[n, p, "base"]
        near(x["reference"], float(ref["price"]) + float(ref["shortfall"]), k)
        near(x["execution"], -float(ref["shortfall"]), k)
        near(x["terminal"], -float(ref["penalty"]), k)
        near(x["payments"], -float(ref["payments"]), k)
        near(x["receipts"], ref["receipts"], k)
        near(x["net"], float(ref["final"]) - 1000, k)
        near(x["net_bp"], ref["net_bp"], k)
        for field, cost in [("taker", 5), ("slippage", 5), ("half_spread", 2)]:
            near(x[field], -float(ref["turnover"]) * cost / 10000, (k, field))
    return len(checked)


def check_closures(cases):
    schedule = {x["symbol"]: x for x in rows("closures.csv", "sources")}
    require(len(schedule) == 6, "futures notices")
    for x in schedule.values():
        release, pub, known, settle = (
            datetime.fromisoformat(x[k])
            for k in ("release", "published", "eligible_from", "settlement")
        )
        require(
            x["version"] == "1"
            and int(x["last_update_ms"]) == 0
            and abs(release - pub) <= timedelta(minutes=1),
            x["code"],
        )
        require(
            known == max(release, pub) + timedelta(minutes=15) and known < settle,
            x["code"],
        )
    truncated = list(rows("closure_coverage.csv"))
    require(
        len(truncated) == 22 and sum(x["admitted"] == "True" for x in truncated) == 16,
        "truncated listing days",
    )
    for rec in truncated:
        notice = schedule[rec["symbol"]]
        require(
            date.fromisoformat(rec["date"])
            >= datetime.fromisoformat(notice["settlement"]).date(),
            rec,
        )
    before = {(x["rule"], x["period"]): x for x in rows("superseded.csv")}
    require(len(before) == 42, "superseded baselines")
    withdrawn = defaultdict(Counter)
    for x in rows("superseded_entries.csv"):
        key = x["rule"], x["period"]
        for col in ("at_cut", "planned_late", "past"):
            withdrawn[key][col] += int(x[col] == "True")
    compared = set()
    for x in rows("closure_impact.csv"):
        key = x["rule"], x["period"]
        require(key not in compared, key)
        compared.add(key)
        for col in ("at_cut", "planned_late", "past"):
            near(x[col], withdrawn[key][col], (key, col))
        for k in ("entries", "forced", "cagr", "final", "drawdown"):
            current = cases[key + ("base",)][k]
            near(x[k + "_retired"], before[key][k], (key, k))
            near(x[k + "_corrected"], current, (key, k))
            near(x["change_" + k], float(current) - float(before[key][k]), (key, k))
    require(compared == set(before), "closure matrix")


def check_interruptions(cases):
    expected = Counter()
    for key, x in cases.items():
        n, p, scenario = key
        if int(x["forced"]):
            expected[n, p, scenario, x["start"]] = int(x["forced"])
        if scenario == "base":
            require(int(x["forced"]) == 0, ("primary settlement", key))
    for x in rows("restarts.csv"):
        if int(x["forced"]):
            expected[x["rule"], "restart", "base", x["start"]] = int(x["forced"])
    actual = Counter()
    notices = {
        x["symbol"]: datetime.fromisoformat(x["settlement"])
        for x in rows("closures.csv", "sources")
    }
    for x in rows("residuals.csv"):
        key = x["rule"], x["period"], x["scenario"], x["origin"]
        actual[key] += 1
        opened, valued = (datetime.fromisoformat(x[k]) for k in ("opened", "valued"))
        require(
            x["scheduled"] == "True"
            and valued == notices[x["symbol"]]
            and opened < valued,
            key,
        )
        val = float(x["proxy"]) * float(x["remaining"])
        require(val > 0 and x["side"] in ("long", "short"), key)
        near(x["penalty"], 0.05 * val, key)
        near(x["stress_penalty"], (1 if x["side"] == "long" else 5) * val, key)
        length = 720 if key[1] == "restart" else int(cases[key[:3]]["days"])
        for prefix in ("", "stress_"):
            near(
                x[prefix + "cagr"],
                (float(x[prefix + "final"]) / 1000) ** (365 / length) - 1,
                key,
            )
    require(expected == actual, "all terminal positions traced")
    dates = {"2021-05-19", "2022-05-12", "2022-11-09", "2024-08-05", "2025-10-10"}
    resumed = set()
    for x in rows("resumption.csv"):
        n, p, day, sym = key = x["rule"], x["period"], x["outage"], x["symbol"]
        require(key not in resumed and day in dates, key)
        resumed.add(key)
        since = datetime.fromisoformat(day)
        a, b, c, d = (
            datetime.fromisoformat(x[k])
            for k in ("opened", "planned", "resumed", "last_exit")
        )
        require(
            a < since and since + DAY <= c <= d and b == a + timedelta(minutes=HOLD[n]),
            key,
        )
        require(c >= b and d - b == timedelta(minutes=int(x["delay_mins"])), key)
        require(
            int(x["exit_fills"]) > 0
            and 0 <= int(x["outage_settlements"]) <= int(x["settlements"]),
            key,
        )
        enter, exit, cost, fund = (
            float(x[k]) for k in ("entry_usdt", "exit_usdt", "friction", "fund")
        )
        near(
            abs(float(x["qty"])),
            float(x["already_closed"]) + float(x["resumed_qty"]),
            key,
        )
        step = float(x["step"])
        cap = min(float(x["previous_volume"]), float(x["first_volume"])) * 0.001
        available = math.floor(cap / step + 1e-10) * step
        first = float(x["first_close_qty"])
        near(first, min(float(x["resumed_qty"]), available), key, tol=1e-8)
        if int(x["exit_fills"]) <= 2 and float(x["already_closed"]) == 0:
            money = first * float(x["first_px"])
            if int(x["exit_fills"]) == 2:
                money += float(x["last_close_qty"]) * float(x["last_px"])
            near(exit, money, key)
        near(cost, (enter + exit) * 0.0012, key)
        signed = 1 if float(x["qty"]) > 0 else -1
        near(x["net"], signed * (exit - enter) + fund - cost, key)
        if key == ("BASIS", "whole", "2022-11-09", "MKR"):
            require(x["ranked_on_exit"] == "False", key)
    require(
        ("BASIS", "whole", "2022-11-09", "MKR") in resumed, "unranked MKR recovered"
    )
    return len(resumed), sum(actual.values())


def check_viewer(cases):
    import json
    from xml.etree import ElementTree

    template = (HERE / "viewer.html.in").read_text()
    left, extra_template = template.split("@@DATA@@")
    middle, right = extra_template.split("@@HEADLINES@@")
    page = (HERE / "tables" / "report.html").read_text()
    require(page.startswith(left) and page.endswith(right), "offline viewer template")
    # Compare embedded values with both batches and all 54 announcement cells.
    text, summary = page[len(left) : -len(right)].split(middle)
    data = json.loads(text)
    extra = json.loads(summary)
    for x in rows("headline_capacity.csv"):
        key = f"{x['sample']}_{x['kind']}_{x['minutes']}_{x['delay']}"
        a = extra.pop(key)
        for k, value in a.items():
            near(value, x[k], (key, k))
    require(not extra, "viewer announcement cells")
    quote_count = 0
    for file in ("passive.csv", "arrival.csv"):
        for x in rows(file):
            mode = (
                x["execution"]
                if "execution" in x
                else ("full" if float(x["depth"]) == 1 else "half")
            )
            a = data[x["rule"]]["quotes"][mode][x["sample"]]
            for k, value in a.items():
                if x[k]:
                    near(value, x[k], (file, x["rule"], mode, k))
                else:
                    require(value is None, (file, x["rule"], mode, k))
            quote_count += 1
    require(quote_count == 112, "viewer order samples")
    require(set(data) == set(RULES), "visible rules")
    for (n, p, scenario), row in cases.items():
        rec = data[n]["periods"][p]
        near(rec["variants"][scenario], row["cagr"], (n, p, scenario))
        if scenario == "base":
            for k in (
                "final",
                "cagr",
                "drawdown",
                "days",
                "requested",
                "submitted",
                "forced",
                "max_hold",
                "max_exposure",
            ):
                near(rec[k], row[k], (n, p, k))
            for k in ("start", "end", "last_entry"):
                require(rec[k] == row[k], (n, p, k))
            require(
                len(rec["nav"]) == len(rec["entries"]) == int(row["days"]),
                (n, p, "chart dates"),
            )
    for x in rows("daily.csv.gz"):
        n, p = x["rule"], x["period"]
        i = (date.fromisoformat(x["date"]) - window(n, p)[0]).days
        rec = data[n]["periods"][p]
        near(rec["nav"][i], x["nav"], (n, p, i, "visible equity"), tol=0.000051)
        near(rec["entries"][i], x["opened"], (n, p, i, "opens"))
    # Check every percentage printed in the script-free figure, in column order.
    root = ElementTree.parse(HERE / "tables" / "costs.svg").getroot()
    labels = [
        x.text for x in root.iter() if x.tag.endswith("}text") and x.text.endswith("%")
    ]
    values = []
    for f in ("first0", "first5", "first12", "adverse12"):
        for n in RULES:
            v = data[n]["periods"]["late"]["prices"][f]
            values.append(f"{v:+.2%}".replace("-", "−"))
    require(labels == values, "static figure")
    for x in rows("price_checks.csv"):
        n, p = x["rule"], x["period"]
        f = x["reference"] + str(int(float(x["bps"])))
        near(data[n]["periods"][p]["prices"][f], x["cagr"], (n, p, f))


def evidence():
    checked = Counter()
    for x in rows("archives.csv.gz", "sources"):
        k = x["kind"]
        require(x["status"] in ("ok", "404"), k)
        if x["status"] == "ok":
            require(
                x["verified"] == "1" and len(x["sha256"]) == 64 and int(x["bytes"]) > 0,
                k,
            )
        checked[k] += 1
    require(
        checked
        == Counter(
            dict(m1=3309, m5=3309, mark=3309, premium=3309, fund=3309, oi=65736 + 978)
        ),
        checked,
    )
    require(
        sum(int(x["contract_days"]) for x in rows("coverage.csv")) == 77760, "coverage"
    )
    require(
        sum(int(x["settlements"]) for x in rows("settlements.csv")) == 274525,
        "settlements",
    )
    audits = list(rows("audits.csv"))
    require(len(audits) == 196, "audit count")
    for x in audits:
        require(max(float(x[k]) for k in ("nav_diff", "stress_diff")) < 2e-7, x)
        require(
            0 <= int(x["positive_ms"]) <= int(x["same_minute"]) <= int(x["funding"]), x
        )
        require(float(x["abs_overlap_usdt"]) >= 0, x)
        if x["scenario"] == "base":
            require(int(x["same_minute"]) == 0 and float(x["abs_overlap_usdt"]) == 0, x)
    for filename, fields in [
        ("prefix.csv", ("signal_mismatch",)),
        ("prefix_ledger.csv", ("record_mismatch", "nav_mismatch")),
    ]:
        checks = list(rows(filename))
        require(all(int(row[k]) == 0 for k in fields for row in checks), filename)
        if filename == "prefix.csv":
            require(
                len(checks) == 12
                and max(float(x["feature_error"]) for x in checks) < 1e-13,
                filename,
            )
        else:
            require(
                len(checks) == 55 and sum(int(x["records"]) for x in checks) == 241154,
                filename,
            )
    require(
        sum(
            int(row["n"])
            for row in rows("macro.csv")
            if row["group"] == "BTC" and row["metric"] == "abs_0_5"
        )
        == 140,
        "BLS coverage",
    )
    return sum(checked.values()), sum(int(x["records"]) for x in audits)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--seal",
        action="store_true",
        help="Maintainer only: rebuild hashes after all checks",
    )
    args = p.parse_args()
    if not args.seal:
        hashes()
    cases = check_summary(RULES)
    dates, trades = check_path(cases)
    resets = restarts(RULES)
    passes = outcomes(cases, resets)
    variants = check_extensions(cases)
    windows = check_event_windows()
    pool, disputed = check_lineage(cases)
    coverage = check_positioning()
    check_closures(cases)
    resumed, scheduled = check_interruptions(cases)
    print(f"Traced {resumed} post-outage exits and {scheduled} terminal outcomes.")
    prices = check_prices(cases)
    check_viewer(cases)
    check_pairs()
    quote_cases = check_quotes()
    nfiles, nlines = evidence()
    total = hashes(args.seal)
    print(
        f"Reviewed {pool} admissions, {disputed} raw discrepancy dates, {coverage} valid OI windows."
    )
    print(f"Cross-checked {quote_cases} quote and {prices} price scenarios.")
    print(f"Cross-checked {variants} execution clocks and {windows} event summaries.")
    print(
        f"OK: {total} file hashes, {nfiles} archive requests, {len(cases)} cases, {dates} account-days, {trades} trades, {nlines} audit entries"
    )
    print(
        f"Monthly 720-day restarts: {sum(map(len, resets.values()))}. Passing all numerical criteria: {passes}/{len(RULES)}."
    )


if __name__ == "__main__":
    main()
