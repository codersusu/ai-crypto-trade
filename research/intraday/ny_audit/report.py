"""Generate one self-contained, no-network Chinese audit viewer from release CSVs."""

import json
from collections import defaultdict, OrderedDict
from offline import ROOT, T, rows, check, close

NAMES = {
    "raw_4": "直接跟随 · 4 小时",
    "raw_7": "直接跟随 · 7 小时",
    "raw_8": "直接跟随 · 8 小时",
    "raw_dual": "直接跟随 · 两市确认",
    "M2_4": "M2 · 4 小时",
    "M2_7": "M2 · 7 小时",
    "M2_8": "M2 · 8 小时",
    "M2_dual": "M2 · 两市确认",
    "M2_F": "M2 · F 退出",
    "orb_4": "突破对照 · 4 小时",
    "orb_8": "突破对照 · 8 小时",
}
PERIODS = {
    "test": "2023.01 — 2026.11",
    "late": "2025.01 — 2026.11",
    "test_early": "2023.01 — 2024.12",
    "all": "2021.01 — 2026.11",
    "early": "2021.01 — 2024.12",
}
COLS = "trades net win cagr mtm_dd mark_dd dd gross commission friction funding mean_bp best worst avg_size".split()


def value(s):
    return round(float(s), 8) if s else None


def summary(r):
    return {k: value(r.get(k)) for k in COLS}


def detail(r):
    z = (
        r["date"],
        r["asset"],
        int(r["side"]),
        float(r["qty"]),
        round(float(r["entry_px"]), 5),
        round(float(r["exit_px"]), 5),
    )
    result = [
        *z,
        *(
            round(float(r[k]), 5)
            for k in ["commission", "friction", "funding", "net", "after"]
        ),
        int(r["extend"]),
        int(r["end"]) - int(r["t"]),
    ]
    return result


def combined():
    """Only materialize observed simulations, not interpolated combinations."""
    columns = ("net", "trades", "mtm_dd", "cagr", "contribution", "switches")
    data = defaultdict(dict)
    for name in ("joint_clock.csv", "exposures.csv.gz"):
        for r in rows(name):
            if (
                r["period"] != "test"
                or r["rule"] != "M2_8"
                or r["case"] not in ("base", "joint")
                or r.get("market", "tape") != "tape"
            ):
                continue
            if (r["inputs"] == "original") != (r["training"] == "minute"):
                continue
            key = r["inputs"] + "_" + r["case"]
            sub = r.get("remove", r.get("cohort"))
            if sub not in (
                "none",
                "one",
                "five",
                "month",
                "BTC",
                "ETH",
                "long",
                "short",
                "all",
            ):
                continue
            check(sub not in data[key], key, sub)
            data[key][sub] = {c: value(r[c]) for c in columns if c in r}
    check(len(data) == 6, "execution scenarios")
    for key, v in data.items():
        check(len(v) == 9, key, len(v))
        close(v["all"]["net"], v["none"]["net"], key)
        for a, b in (("BTC", "ETH"), ("long", "short")):
            close(v[a]["contribution"] + v[b]["contribution"], v["none"]["net"], key)
    return data


def emit():
    groups = {p: {} for p in PERIODS}

    def add(r, key):
        groups[r["period"]][key] = dict(
            **summary(r),
            start=r["start"],
            stop=r["stop"],
            n=int(r["attempts"]),
            ledger=[],
            stress={},
            curve=[],
        )

    for r in rows("performance.csv"):
        if r["data"] != "gaps" or r["period"] not in PERIODS:
            continue
        if r["case"] == "base":
            add(r, r["rule"])
        else:
            groups[r["period"]][r["rule"]]["stress"][r["case"]] = summary(r)
    for r in rows("matched.csv.gz"):
        if (
            r["period"] in PERIODS
            and r["asset"] == "picked"
            and r["subset"] == "both"
            and r["rule"] == "orb"
        ):
            add(r, "orb_" + r["hold"])
    for filename in ["model", "raw", "matched"]:
        for r in rows(filename + "_trades.csv.gz"):
            any_group = groups.get(r["period"])
            if (
                not any_group
                or r.get("data", "gaps") != "gaps"
                or r["status"] != "filled"
            ):
                continue
            rule = r["rule"]
            if filename == "matched":
                if rule != "orb":
                    continue
                rule = "orb_" + r["hold"]
            if rule not in any_group:
                continue
            s = any_group[rule]
            s["ledger"].append(detail(r))
            s["curve"].append(
                (float(r["mtm_high"]), float(r["mtm_low"]), float(r["mtm_dd"]))
            )
    for r in rows("leave_out.csv"):
        if r["remove"] not in ("one", "five", "month", "ten"):
            continue
        groups[r["period"]][r["rule"]]["stress"][r["remove"]] = dict(
            **summary(r), dates=r["dates"]
        )
    for r in rows("ticks_performance.csv"):
        if (
            r["period"] in PERIODS
            and r["case"] == "base"
            and r["lag"] == "500"
            and float(r["fee"]) == 5
            and float(r["impact"]) == 3
            and float(r["participation"]) == 0.01
        ):
            groups[r["period"]][r["rule"]]["stress"]["ticks"] = summary(r)
    for r in rows("block_returns.csv"):
        if (
            r["period"] in PERIODS
            and r["control"] == "cash"
            and r["block"] == "30"
            and r["rule"] in NAMES
        ):
            g = groups[r["period"]][r["rule"]]
            g["ci"] = [
                value(r[k])
                for k in (
                    "annual_low",
                    "annual_high",
                    "annual_sim_low",
                    "annual_sim_high",
                    "p_adjusted",
                )
            ]
    for p, rules in groups.items():
        for key, z in rules.items():
            lines = z["ledger"]
            check(len(lines) == z["trades"], p, key, len(lines), z["trades"])
            close(lines[-1][10] - 1000, z["net"], p, key, tol=0.00002)
            peak = 1000.0
            worst = 0.0
            years = OrderedDict()
            for row, (high, low, dd) in zip(lines, z.pop("curve"), strict=True):
                y = row[0][:4]
                if y not in years:
                    previous = next(reversed(years.values()))[1] if years else 1000
                    years[y] = [previous, None, 0, 0]
                years[y][1] = row[10]
                years[y][2] += 1
                years[y][3] += int(row[9] > 0)
                fall = max(dd, 1 - low / peak)
                peak = max(high, peak)
                row.append(round(fall, 7))
                worst = max(worst, fall)
            close(worst, z["mtm_dd"], p, key, tol=1e-6)
            z["years"] = years
    scores = {
        r["date"]: [value(r["M2_bp"]), value(r["F_bp"]), int(r["dual"])]
        for r in rows("predictions_gaps.csv.gz")
    }
    claims = defaultdict(list)
    for r in rows("reconciliation.csv"):
        claims[r["claim"]].append(
            [
                r["venue"],
                r["period"],
                r["rule"],
                r["case"],
                r["metric"],
                r["unit"],
                float(r["target"]),
                r["variant"],
                value(r["actual"]),
                r["rounds_equal"] == "True",
            ]
        )
    check(len(claims) == 74, "claim count")
    december = {}
    for v in ("okx", "gate", "bitget"):
        z = defaultdict(dict)
        for r in rows(f"dec_{v}_performance.csv"):
            if r["case"] in ("base", "joint", "without_dec04") and r["rule"] in (
                "M2_8",
                "M2_dual",
                "M2_F",
            ):
                z[r["selection"]][r["rule"] + "_" + r["case"]] = summary(r)
        z["days"] = [r for r in rows(f"dec_{v}_scores.csv")]
        december[v] = z
    return dict(
        names=NAMES,
        periods=PERIODS,
        scores=scores,
        results=groups,
        claims=claims,
        dec=december,
        combined=combined(),
    )


def render():
    raw = json.dumps(
        emit(), separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).replace("<", r"\u003c")
    template = (ROOT / "viewer.html.in").read_text(encoding="utf-8")
    check(template.count("@@DATA@@") == 1)
    return template.replace("@@DATA@@", raw)


if __name__ == "__main__":
    target = T / "report.html"
    target.write_text(render(), encoding="utf-8")
    print("Report", target.stat().st_size, "bytes")
