"""Portable offline verifier. Run python3 -I verify.py in the audit directory."""

import argparse
from bisect import bisect_right
from collections import Counter
import hashlib
import math
from statistics import median
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from offline import check, close, rows, group, standardized, stamp, replay, T  # noqa: E402
from cashcheck import audit, rates  # noqa: E402
from report import render  # noqa: E402

MANIFEST = HERE / "checksums.sha256"


def manifest():
    files = [
        f
        for f in HERE.iterdir()
        if f.is_file() and f != MANIFEST and not f.name.startswith(".")
    ]
    for directory in ("sources", "tables"):
        files.extend(
            p
            for p in (HERE / directory).rglob("*")
            if p.is_file() and not p.name.startswith(".")
        )
    hashes = []
    for p in sorted(files):
        check(
            p.resolve().is_relative_to(HERE) and not p.is_symlink(), "external path", p
        )
        with p.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        hashes.append(digest + "  " + p.relative_to(HERE).as_posix() + "\n")
    return "".join(hashes)


def old():
    restarts = {(r["asset"], r["period"]): r for r in rows("legacy_restarts.csv")}
    check(len(restarts) == 10, "restarts")
    for k, r in restarts.items():
        close(r["expected"], r["final"], k, tol=1e-7)
    for r in rows("legacy_errors.csv"):
        check(float(r["max_error"]) < 1e-6, r)
    q = group(rows("legacy_fills.csv.gz"), ["asset", "trade"])
    legs = group(rows("legacy_trades.csv.gz"), ["asset"])
    n = len(q)
    first = 1609459200000
    count = 0
    for (asset,), items in legs.items():
        times, values = rates("binance", asset)
        account = 1000.0
        for j, r in enumerate(items):
            h = q.pop((asset, str(j)))
            count += len(h)
            close(account, r["before"], asset, j)
            check(
                int(r["order"]) == j
                and int(r["entry"]) == int(r["minute"]) * 60 + 2 == int(h[0]["second"]),
                r,
            )
            check(int(h[-1]["second"]) == int(r["exit"]), r)
            qty = int(r["lots"])
            last = first + int(r["entry"]) * 1000 + 999
            charge = paid = received = 0.0
            for i, f in enumerate(h):
                units = int(f["lots"])
                p = float(f["price"])
                fee = abs(units) * 0.001 * p * 0.0005
                close(fee, f["commission"], r)
                end = first + int(f["second"]) * 1000 + 999
                check(last <= end and units != 0, asset, j, i)
                for t in times[bisect_right(times, last) : bisect_right(times, end)]:
                    z = values[t]
                    tax = qty * 0.001 * float(z["price"]) * float(z["rate"])
                    paid += max(0, tax)
                    received += max(0, -tax)
                    account -= tax
                last = end
                if i == 0:
                    check(units == qty and int(f["why"]) == 0, asset, j)
                    close(p, r["entry_px"], asset, j)
                    delta = -fee
                else:
                    check(units < 0 and qty >= -units, asset, j)
                    qty += units
                    delta = -units * 0.001 * (p - float(r["entry_px"])) - fee
                close(delta, f["flow"], asset, j)
                charge += fee
                account += delta
                close(account, f["cash"], asset, j)
            check(qty == 0, asset, j, "inventory")
            for c, x in {
                "fee": charge,
                "paid": paid,
                "received": received,
                "after": account,
            }.items():
                close(r[c], x, asset, j, c)
            close(float(r["before"]) + float(r["net"]), account, r)
        close(account, restarts[asset, "whole"]["final"], asset, "final")
    check(not q and n == 1595 and count == 3424, n, count)
    print(
        "Original NY_ORB", n, "trades,", count, "fills and 10 account restarts verified"
    )


def december():
    coeff = group(rows("coefficients_gaps.csv.gz"), ["month", "model"])
    counts = {}
    for venue in ("okx", "gate", "bitget"):
        name = f"dec_{venue}_"
        dates = list(rows(name + "calendar.csv"))
        check(len(dates) == 20, venue)
        valid = {}
        for d in dates:
            check(
                int(d["t"]) * 60000 + 1580515200000 == stamp(d["date"], 10),
                venue,
                d["date"],
            )
            choices = {}
            for s in ("BTC", "ETH"):
                r = float(d[s + "_close"]) / float(d[s + "_start"]) - 1
                close(r, d[s + "_ret"], venue, s, "opening")
                if int(d[s + "_bars"]) == 35:
                    choices[s] = r
            if len(choices) == 2:
                s = max(choices, key=lambda a: abs(choices[a]))
                if abs(choices[s]) >= 0.006:
                    valid[d["date"]] = (s, 1 if choices[s] > 0 else -1)
        features = {r["date"]: r for r in rows(name + "features.csv.gz")}
        score = {r["date"]: r for r in rows(name + "scores.csv")}
        check(
            valid.keys() == score.keys() == features.keys() and len(valid) == 10,
            venue,
            "signals",
        )
        for date, (s, u) in valid.items():
            w = score[date]
            check(s == w["asset"] and int(w["side"]) == u, venue, date)
            agrees = all(
                w[k] and float(w[k]) * u > 0 for k in ("perp_flow", "spot_flow")
            )
            check(int(w["dual"]) == agrees, venue, date, "dual")
            for model, decision in [("M2", "accept"), ("F", "F")]:
                model_rows = coeff["2026-12", model]
                names = [
                    z["feature"]
                    for z in model_rows
                    if not z["feature"].startswith("missing_")
                ]
                params = [
                    [float(z[k]) for z in model_rows]
                    for k in ("fill", "mean", "sd", "beta")
                ]
                xx = standardized(
                    features[date],
                    names,
                    *params[:3],
                    float(model_rows[0]["clip"]),
                    model == "F",
                )
                p = float(model_rows[0]["intercept"]) + math.fsum(
                    b * v for b, v in zip(params[3], xx, strict=True)
                )
                close(p, w[model + "_bp"], venue, date, model, tol=1e-7)
                check((p > 0) == (w[decision] == "True"), venue, date, model)
        counts[venue] = sum(r["accept"] == "True" for r in score.values())
        for (selection, rule, case), g in group(
            rows(name + "trades.csv.gz"), ["selection", "rule", "case"]
        ).items():
            chosen = {
                d
                for d, w in score.items()
                if selection == "raw"
                or w["given" if selection == "listed" else "accept"] == "True"
            }
            check(chosen == {r["date"] for r in g}, venue, selection, rule, case)
            for r in g:
                k = rule.split("_")[-1]
                if k in ("F", "dual"):
                    z = score[r["date"]][k]
                    check(int(r["extend"]) == int(z in ("1", "True")), r)
    check(counts == {"okx": 4, "gate": 5, "bitget": 5}, counts)
    print(
        "December 3 local calendars, 60 forecasts, selections and continuation flags",
        counts,
    )


def reconcile():
    claims = list(rows("claims.csv", HERE / "sources"))
    checks = list(rows("reconciliation.csv"))
    check(len(claims) == 74 and len(checks) == 159, "totals")
    coverage = Counter()
    for r in checks:
        i = int(r["claim"])
        check(1 <= i <= 74, r)
        c = claims[i - 1]
        check(all(r[k] == v for k, v in c.items() if k != "target"), i, r, c)
        close(c["target"], r["target"], r)
        diff = float(r["actual"]) - float(c["target"])
        close(diff, r["difference"], i, "gap", tol=1e-8)
        match = abs(diff) < (0.005 - 1e-10 if r["unit"] != "n" else 1e-9)
        check(match == (r["rounds_equal"] == "True"), r)
        check((T / r["file"]).is_file(), r)
        coverage[i] += 1
    check(len(coverage) == 74)
    raw = [
        r
        for r in checks
        if r["variant"] == "gaps" and r["evidence"] == "raw_reconstruction"
    ]
    ml = [
        r
        for r in checks
        if r["variant"] == "gaps" and r["evidence"] == "independent_model"
    ]
    check(len(raw) == 29 and all(r["rounds_equal"] == "True" for r in raw), "raw")
    check(len(ml) == 19 and all(r["rounds_equal"] == "False" for r in ml), "model")
    forensic = list(rows("dec_okx_possibilities.csv"))
    check(len(forensic) == 32 * 3, "scenarios")
    flags = [
        {
            r["flags"]
            for r in forensic
            if r["case"] == k and abs(float(r["net"]) - v) < 0.005
        }
        for k, v in (("base", 10.99), ("joint_moving", -7.09))
    ]
    check(flags[0] & flags[1] == {"d10100"}, "conditional OKX reconciliation")
    for d in rows("score_bounds.csv"):
        if d["period"] == "late" and float(d["band_bp"]) == 5:
            check(d["excluded"] == "True" and int(d["possible"]) == 118, d)
    print(
        "All 74 source claims accounted for. Binance B raw 29/29 at stated precision, M2 0/19"
    )


def concentration():
    pieces = group(
        rows("exposures.csv.gz"),
        ["market", "period", "rule", "case", "inputs", "training"],
    )
    path = group(rows("performance.csv"), ["data", "period", "rule", "case"])
    tape = group(
        rows("joint_clock.csv"),
        ["period", "rule", "case", "inputs", "training", "remove"],
    )
    for k, data in pieces.items():
        market, period, rule, case, inputs, training = k
        x = {r["cohort"]: r for r in data}
        check(len(data) == len(x) == 9, k)
        full = x["all"]
        for pair in (
            ("BTC", "ETH"),
            ("long", "short"),
            ("BTC_long", "BTC_short", "ETH_long", "ETH_short"),
        ):
            check(
                sum(int(x[c]["trades"]) for c in pair) == int(full["trades"]), k, pair
            )
            close(
                math.fsum(float(x[c]["contribution"]) for c in pair),
                full["net"],
                k,
                pair,
            )
        if market == "tape":
            parent = tape[period, rule, case, inputs, training, "none"]
        elif period.isnumeric():
            continue
        else:
            parent = path["gaps", period, rule, case]
        check(len(parent) == 1, k)
        for col in ("trades", "net", "mtm_dd"):
            close(parent[0][col], full[col], k, col)
    check(len(pieces) > 100, "missing concentration results")
    print(
        "Exposure contributions and independent account controls verified", len(pieces)
    )


def volumes():
    x = {(v["date"], v["asset"]): v for v in rows("coinbase_minutes.csv.gz")}
    hist = {}
    seen = complete = different = 0
    days = set()
    changed = []
    for r in rows("coinbase_minutes.csv.gz", HERE / "sources"):
        d, s = key = r["date"], r["asset"]
        t = stamp(d, 10) // 1000
        check(key not in days and t == int(r["end_s"]) == int(r["start_s"]) + 1800, key)
        days.add(key)
        ok = r["used"] == r["unique"] == "30"
        check(ok == (r["complete"] == "True") == bool(r["volume1"]), key)
        if ok:
            complete += 1
            close(float(r["vol0"]) + float(r["vol1"]), r["volume1"], key)
            different += int(abs(float(r["difference"])) > 1e-8)
        if key in x:
            seen += 1
            if x[key]["flip"] == "True":
                changed.append(key)
        for k in ("volume1", "volume15"):
            z = hist.setdefault((s, k), [])
            if key in x:
                denom = median(v for v in z[-20:] if v is not None)
                if r[k]:
                    close(float(r[k]) / denom, x[key]["mult_" + k], key, k)
                else:
                    check(not x[key]["mult_" + k], key, k)
            z.append(float(r[k]) if r[k] else None)
    check((len(days), complete, different, seen) == (3170, 3168, 21, 644), "CB volumes")
    check(changed == [("2024-01-12", "BTC")], "unexpected flip", changed)
    alt = {r["method"]: r for r in rows("coinbase_trace.csv")}
    for name, r in alt.items():
        check(int(r["flips"]) == int(name in ("minute", "only_incomplete")), name)
    check(
        float(alt["base"]["score_jan12"]) > 0 > float(alt["minute"]["score_jan12"]),
        "threshold",
    )
    print(
        "Coinbase volume histories", len(days), "windows and", seen, "rolling medians"
    )


def receipts():
    a = {(r["date"], r["asset"]): r for r in rows("coinbase_arrival.csv")}
    check(
        len(a) == 104 and sum(int(r["records"]) for r in a.values()) == 44299003,
        "Coinbase samples",
    )
    for (d, s), r in a.items():
        dec = stamp(d, 10) * 1000
        check(
            dec == int(r["decision_us"])
            and dec - 1800000000 <= int(r["start_us"]) <= int(r["end_us"]) < dec,
            d,
            s,
        )
        check(int(r["max_local_us"]) <= dec + 500000, d, s)
        check(float(r["volume_0"]) <= float(r["volume_500"]), d, s)
        close(r["volume_500"], r["volume"], d, s)
    coeff = {
        r["month"]: r
        for r in rows("coefficients_gaps.csv.gz")
        if r["feature"] == "cb20" and r["model"] == "M2"
    }
    seen = set()
    for r in rows("coinbase_scores.csv"):
        key = r["date"], r["asset"]
        q = a[key]
        term = coeff[key[0][:7]]
        w = r["wait"]
        seen.add((*key, w))
        close(r["alternative"], q["volume" if w == "all" else "volume_" + w], key, w)
        close(q["cb_open_0"], float(q["cb_mult_0"]) * float(r["median20"]), key)

        def contribution(x):
            z = (float(x) - float(term["mean"])) / float(term["sd"])
            return min(3, max(-3, z)) * float(term["beta"])

        diff = contribution(
            float(r["alternative"]) / float(r["median20"])
        ) - contribution(q["cb_mult_0"])
        close(float(q["M2_bp"]) + diff, r["new_bp"], key, w)
        check((float(q["M2_bp"]) > 0) == (float(r["new_bp"]) > 0), key, w)
    check(len(seen) == 66, "receipt clocks")
    print("Coinbase exchange-time and receipt-time volume checks", len(a), len(seen))


def evidence():
    inputs = HERE / "sources"
    current = list(rows("prints.csv.gz", inputs))
    check(len(current) == len({r["date"] for r in current}) == 644, "single prints")
    check(sum(int(r["rows"]) for r in current) == 3518688041, "record count")
    prior = list(rows("legacy_seconds.csv", inputs))
    check(
        len(prior) == 142 and sum(int(r["prints"]) for r in prior) == 6407239207,
        "old inputs",
    )
    sales = list(rows("bybit_window.csv.gz", inputs))
    check(
        len(sales) == 343 and sum(int(r["records"]) for r in sales) == 806809231,
        "Bybit windows",
    )
    check(
        all(r["changed"] == "False" for r in rows("api_selection.csv.gz")),
        "opening discrepancy",
    )
    check(
        all(
            int(r["sign_changes"]) == 0 and float(r["max_error"]) < 1e-6
            for r in rows("solver.csv")
        ),
        "solver",
    )
    for r in rows("feature_oracle.csv"):
        check(int(r["absent_diff"]) == 0 and float(r["max_error"]) < 1e-8, r)
    # Do not silently include forecast labels or later settlements in training.
    for r in rows("windows_gaps.csv"):
        check(int(r["asof_ms"]) > int(r["last_label_ms"]), r)
    for r in rows("oi_arrivals.csv"):
        check(int(r["decision_us"]) - int(r["asof_us"]) >= 900000000, r)
        if r["received_us"]:
            check(int(r["received_us"]) <= int(r["asof_us"]), r)
    for period in ("all", "early", "test", "test_early", "late", "published"):
        p = [r for r in rows("shapley.csv") if r["period"] == period]
        check(len(p) == 6, period)
        close(
            float(p[0]["full"]) - float(p[0]["base"]),
            math.fsum(float(r["contribution"]) for r in p),
            period,
        )
    print(
        "Tape counts, time ordering, features, independent solver and six-factor attribution verified"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seal",
        action="store_true",
        help="Maintainer only: replace checksum file after checking a new release",
    )
    opt = parser.parse_args()
    hashes = manifest()
    if not opt.seal:
        saved = MANIFEST.read_text(encoding="utf-8")
        check(
            saved == hashes,
            "changed, absent or extra release files",
            sorted(set(saved.splitlines()) ^ set(hashes.splitlines()))[:8],
        )
    evidence()
    concentration()
    volumes()
    receipts()
    old()
    replay()
    december()
    audit()
    reconcile()
    check(
        render() == (T / "report.html").read_text(encoding="utf-8"),
        "viewer not current",
    )
    check(manifest() == hashes, "changed during verification")
    if opt.seal:
        MANIFEST.write_text(hashes, encoding="utf-8")
    print(
        "Verified",
        len(hashes.splitlines()),
        "files and regenerated the identical offline HTML",
    )


if __name__ == "__main__":
    main()
