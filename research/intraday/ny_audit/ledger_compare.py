"""Read-only, offline CSV exchange for one account and one independent interval.

No file argument prints our normalized reference. --against FILE compares only
the reported cells, keeping row coverage separate. Omitted values never count
as agreement. Dates are local signal days. Epochs are UTC milliseconds.
"""

import argparse
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
import gzip
from pathlib import Path
import sys
from offline import check, close, rows, stamp

PERIODS = {
    "early": ("2021-01-01", "2025-01-01"),
    "late": ("2025-01-01", "2026-12-01"),
    "all": ("2021-01-01", "2026-12-01"),
    "test": ("2023-01-01", "2026-12-01"),
    "test_early": ("2023-01-01", "2025-01-01"),
    "dec": ("2026-12-01", "2026-12-29"),
}
CASH = set("before after commission friction gross funding net fee slip flow".split())
TICKET = "before qty entry_ms entry_px exit_ms exit_px gross commission friction funding net after".split()
DAILY = (
    "date asset side decision_ms opening_bp M2_bp selected judge_ms extend F_bp".split()
    + TICKET
)
FLOW = "date leg asset action side time_ms qty px fee slip rate flow".split()
TEXT = {"action", "asset"}
EXACT = {"leg", "side", "selected", "extend"}
TOL = Decimal("0.000002")


def account(
    venue="binance",
    period="test",
    rule="M2_8",
    listed=False,
    flows=False,
    trades_only=False,
):
    a, b = PERIODS[period]
    model = rule.startswith("M2_")
    if venue == "binance":
        check(not listed, "no listed Binance signals")
        projections = rows("predictions_gaps.csv.gz")
        opening = {z["date"]: z["r"] for z in rows("calendar.csv.gz")}
        source = "model" if model else "raw"

        def include(z):
            return z["data"] == "gaps" and z["period"] == period and z["rule"] == rule
    else:
        check(
            period == "dec" and (model or not listed),
            "use dec for local checks and listed only for M2",
        )
        source = "dec_" + venue
        projections = rows(source + "_scores.csv")
        opening = {}
        subset = ("listed" if listed else "own") if model else "raw"

        def include(z):
            return (
                z["selection"] == subset and z["case"] == "base" and z["rule"] == rule
            )

    suffix = "_events.csv.gz" if flows else "_trades.csv.gz"
    fills = [z for z in rows(source + suffix) if include(z)]
    check(fills, "unsupported rule, venue or period")
    if flows:
        count = {}
        for r in fills:
            d = r["date"]
            count[d] = count.get(d, 0) + 1
            yield {**{k: r.get(k, "") for k in FLOW}, "leg": str(count[d])}
        return
    by_day = {z["date"]: z for z in fills}
    check(len(by_day) == len(fills), "duplicate dates")
    balance = "1000"
    for r in projections:
        d = r["date"]
        if not a <= d < b:
            continue
        z = by_day.pop(d, None)
        accept = not model or r["given" if listed else "accept"] == "True"
        check(accept == bool(z), d, "selection")
        if not accept and trades_only:
            continue
        rec = dict.fromkeys(DAILY, "")
        dec = stamp(d, 10)
        rec.update(
            date=d,
            asset=r["asset"],
            side=r["side"],
            decision_ms=str(dec),
            opening_bp=str(Decimal(r.get("r") or opening[d]) * 10000),
            M2_bp=r["M2_bp"] if model else "",
            selected=str(int(accept)),
            before=balance,
            after=balance,
        )
        if z:
            check(
                z["asset"] == r["asset"]
                and z["side"] == r["side"]
                and z["status"] == "filled",
                d,
            )
            check(int(z["decision_ms"]) == dec, d)
            close(balance, z["before"], d)
            rec.update({k: z[k] for k in TICKET})
            balance = z["after"]
            if int(z["judge"]):
                rec["judge_ms"] = str(dec + 60000 * (int(z["judge"]) - int(z["t"])))
                rec["extend"] = z["extend"]
                if rule == "M2_F":
                    rec["F_bp"] = r["F_bp"]
        yield rec
    check(not by_day, "extra trades", list(by_day))


def parse(v):
    try:
        x = Decimal(v)
    except InvalidOperation as exc:
        raise ValueError("invalid number") from exc
    check(x.is_finite(), "non-finite number")
    return x


def index(records, fields):
    output = {}
    for r in records:
        check(None not in r and None not in r.values(), "incomplete CSV row")
        d = r["date"]
        check(date.fromisoformat(d).isoformat() == d, "expected YYYY-MM-DD")
        key = (d, r.get("leg", ""))
        if "leg" in fields:
            check(
                key[1].isdigit() and str(int(key[1])) == key[1] and int(key[1]) > 0,
                "invalid leg",
            )
        check(key not in output, "duplicate key", key)
        for k, s in r.items():
            if k in TEXT and s:
                check(
                    s
                    in (
                        ("BTC", "ETH")
                        if k == "asset"
                        else ("open", "close", "funding", "wait")
                    ),
                    k,
                )
            elif k != "date" and s:
                parse(s)
        output[key] = r
    return output


def compare(ours, other, fields, amount_tol=TOL):
    names = other.fieldnames or []
    keys = ["date", "leg"] if "leg" in fields else ["date"]
    check(
        len(names) == len(set(names)) and set(keys) <= set(names) <= set(fields),
        "use a subset of the reference header including the key",
        keys,
    )
    left, right = index(ours, fields), index(other, fields)
    check(left and right, "missing reference or empty comparison CSV")
    check(
        Decimal(0) <= amount_tol <= Decimal("0.005"),
        "cash tolerance must be 0 to 0.005",
    )
    differences = []
    compared = skipped = common = 0
    for key in sorted(left.keys() | right.keys()):
        if key not in left or key not in right:
            differences.append(
                [
                    *key,
                    "row",
                    "present" if key in left else "",
                    "present" if key in right else "",
                ]
            )
            continue
        common += 1
        for k in fields:
            if k in keys:
                continue
            x, y = left[key][k], right[key].get(k, "")
            if not y:
                skipped += bool(x)
                continue
            compared += 1
            if k in TEXT:
                equal = x == y
            else:
                tol = (
                    amount_tol
                    if k in CASH
                    else Decimal(0)
                    if k in EXACT or k.endswith("_ms")
                    else Decimal("1e-9")
                )
                equal = bool(x) and abs(parse(x) - parse(y)) <= tol
            if not equal:
                differences.append([*key, k, x, y])
    return differences, dict(
        ours=len(left),
        supplied=len(right),
        shared_keys=common,
        compared_cells=compared,
        unreported_nonempty_cells=skipped,
        differences_including_keys=len(differences),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--against", type=Path)
    parser.add_argument(
        "--venue", default="binance", choices=("binance", "okx", "gate", "bitget")
    )
    parser.add_argument("--period", default="test", choices=list(PERIODS))
    parser.add_argument("--rule", default="M2_8")
    parser.add_argument(
        "--listed", action="store_true", help="use conditional December entries only"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--flows", action="store_true")
    group.add_argument("--trades-only", action="store_true")
    parser.add_argument(
        "--amount-tol", default=str(TOL), help="absolute USDT, maximum 0.005"
    )
    args = parser.parse_args()
    fields = FLOW if args.flows else DAILY
    data = list(
        account(
            args.venue,
            args.period,
            args.rule,
            args.listed,
            args.flows,
            args.trades_only,
        )
    )
    out = csv.writer(sys.stdout, lineterminator="\n")
    if not args.against:
        out.writerow(fields)
        out.writerows([r[k] for k in fields] for r in data)
        return 0
    reader = gzip.open if args.against.suffix == ".gz" else open
    with reader(args.against, "rt", encoding="utf-8-sig", newline="") as stream:
        diff, totals = compare(
            data, csv.DictReader(stream), fields, parse(args.amount_tol)
        )
    out.writerow(["date", "leg", "field", "ours", "supplied"])
    out.writerows(diff)
    print(totals, file=sys.stderr)
    return int(bool(diff))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, csv.Error) as exc:
        sys.exit("Cannot compare: " + str(exc))
