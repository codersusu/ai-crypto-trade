"""Independent, standard-library-only reproduction of the core B experiment.

Use a separate scalar implementation and small frozen market inputs. Prove
the stored coefficients solve the strictly convex training objective by
checking every normal equation (including the unpenalized intercept). This
does not authenticate the upstream historical data or the absent AI ledger.
"""

from bisect import bisect_right
from collections import defaultdict
import csv
from datetime import datetime, date, time, timedelta
import gzip
import math
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
T = ROOT / "tables"
NY = ZoneInfo("America/New_York")
DAY = 86400000
MINUTE = 60000


def rows(name, root=T):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(root / name, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def check(test, *context):
    if not test:
        raise ValueError(context)


def close(x, y, *context, tol=2e-6):
    check(math.isclose(float(x), float(y), abs_tol=tol, rel_tol=1e-10), *context, x, y)


def stamp(day, hour):
    return int(
        datetime.combine(date.fromisoformat(day), time(hour), tzinfo=NY).timestamp()
        * 1000
    )


def make_signals():
    snapshots = defaultdict(dict)
    for r in rows("api_opening.csv.gz"):
        d = r["date"]
        check(int(r["signal_ms"]) == stamp(d, 10), d)
        check(r["asset"] not in snapshots[d], d)
        snapshots[d][r["asset"]] = r
    decisions = {}
    cal = {r["date"]: r for r in rows("calendar.csv.gz")}
    for d, props in sorted(snapshots.items()):
        check(set(props) == {"BTC", "ETH"} and date.fromisoformat(d).weekday() < 5, d)
        ret = {
            s: float(props[s]["close_px"]) / float(props[s]["open_px"]) - 1
            for s in ("BTC", "ETH")
        }
        s = max(ret, key=lambda c: abs(ret[c]))
        actual = cal[d]
        go = abs(ret[s]) >= 0.006 and all(
            int(w["nonzero"]) == 35 for w in props.values()
        )
        check(go == (actual["signal"] == "True"), d, "signal")
        if not go:
            continue
        side = 1 if ret[s] > 0 else -1
        check(actual["asset"] == s and int(actual["side"]) == side, d, "winner")
        decisions[d] = (s, side, stamp(d, 10), float(props[s]["close_px"]))
    check(len(snapshots) == 1562 and len(decisions) == 644, "opening coverage")
    return decisions


def group(items, fields):
    data = defaultdict(list)
    for r in items:
        data[tuple(r[k] for k in fields)].append(r)
    return data


def standardized(r, features, fill, mu, sd, limit, indicator):
    vector = []
    missing = []
    for i, k in enumerate(features):
        a = r[k]
        missing.append(float(a == ""))
        vector.append(float(a) if a else fill[i])
    if indicator:
        vector += missing
    return [
        min(limit, max(-limit, (v - m) / s)) if s > 1e-14 else 0.0
        for v, m, s in zip(vector, mu, sd, strict=True)
    ]


def fits(mode):
    cc = group(rows("coefficients_" + mode + ".csv.gz"), ["month", "model"])
    features = {r["date"]: r for r in rows("features_" + mode + ".csv.gz")}
    labs = {r["date"]: r for r in rows("labels_" + mode + ".csv.gz")}
    scores = {r["date"]: r for r in rows("predictions_" + mode + ".csv.gz")}
    check(features.keys() == labs.keys() == scores.keys(), mode, "sample coverage")
    count = 0
    equations = 0
    for log in rows("windows_" + mode + ".csv"):
        month, kind = log["month"], log["model"]
        start = month + "-01"
        boundary = stamp(start, 0)
        first = max(
            "2021-01-01", (date.fromisoformat(start) - timedelta(days=730)).isoformat()
        )
        check(first == log["cutoff"] and boundary == int(log["asof_ms"]), month)
        is_f = kind == "F"
        label, done = ("inc_bp", "exit_ms_8") if is_f else ("net_bp_4", "exit_ms_4")
        train = [
            d
            for d, w in labs.items()
            if first <= d < start and w[label] and float(w[done]) < boundary
        ]
        check(len(train) == int(log["n"]) >= 100, kind, month)
        co = cc[month, kind]
        names = [z["feature"] for z in co if not z["feature"].startswith("missing_")]
        check(len(names) == (48 if is_f else 17), kind, month, "columns")
        if is_f:
            check(
                [z["feature"] for z in co[48:]] == ["missing_" + k for k in names],
                month,
            )
        lam = len(train) if is_f else 50
        limit = 4 if is_f else 3
        bias = float(co[0]["intercept"])
        beta = [float(w["beta"]) for w in co]
        mu = [float(w["mean"]) for w in co]
        sd = [float(w["sd"]) for w in co]
        fill = [float(w["fill"]) for w in co]
        for j, c in enumerate(co):
            check(
                float(c["clip"]) == limit
                and float(c["penalty"]) == lam
                and float(c["intercept"]) == bias,
                kind,
                month,
                "objective",
            )
            v = [features[d][names[j % len(names)]] for d in train]
            observed = [float(k) for k in v if k]
            if j >= len(names):
                values = [float(not k) for k in v]
                expected = 0
            else:
                expected = (
                    (
                        statistics.median(observed)
                        if is_f
                        else statistics.fmean(observed)
                    )
                    if observed
                    else 0
                )
                values = [float(k) if k else expected for k in v] if is_f else observed
            mean = statistics.fmean(values) if values else 0
            std = (
                math.sqrt(statistics.fmean((k - mean) ** 2 for k in values))
                if values
                else 0
            )
            close(fill[j], expected, kind, month, "fill", j, tol=1e-9)
            close(mu[j], mean, kind, month, "mean", j, tol=1e-9)
            close(sd[j], std, kind, month, "sd", j, tol=1e-9)

        def pred(d):
            x = standardized(features[d], names, fill, mu, sd, limit, is_f)
            return bias + math.fsum(b * v for b, v in zip(beta, x, strict=True)), x

        gradients = [lam * b for b in beta]
        residuals = []
        for d in train:
            forecast, a = pred(d)
            err = forecast - max(-500, min(500, float(labs[d][label])))
            residuals.append(err)
            for k, v in enumerate(a):
                gradients[k] += err * v
        check(
            abs(math.fsum(residuals)) < 1e-6 and max(map(abs, gradients)) < 1e-5,
            mode,
            kind,
            month,
            max(map(abs, gradients)),
        )
        equations += 1 + len(gradients)
        for d in scores:
            if d[:7] != month:
                continue
            val, _ = pred(d)
            close(val, scores[d][kind + "_bp"], mode, d, kind, tol=1e-7)
            check(
                (val > 0) == (scores[d]["F" if is_f else "accept"] == "True"), d, kind
            )
            count += 1
    check(count == 790 and len(cc) == 96, mode, count)
    print(
        "Ridge",
        mode,
        len(cc),
        "monthly fits,",
        equations,
        "normal equations,",
        count,
        "predictions",
    )
    return scores, labs


def inputs():
    prices = {}
    for q in rows("replay_prices.csv.gz"):
        day = q["date"]
        check(int(q["signal_ms"]) == stamp(day, 10))
        prices[day, int(q["offset"])] = (
            float(q["open"]),
            math.floor(float(q["volume"]) * 10 + 1e-10),
        )
    flow = {}
    for v in rows("replay_flows.csv.gz"):
        flow[v["date"]] = all(
            v[p + "_complete"] == "True"
            and int(v["direction"])
            * (2 * float(v[p + "_buy"]) - float(v[p + "_turnover"]))
            > 0
            for p in ("spot", "perp")
        )
    marks = {
        z["date"]: [0.0] + [float(z["k" + str(j)]) for j in range(1, 487)]
        for z in rows("replay_marks.csv.gz")
    }
    rates = {}
    times = {}
    for s in ("BTC", "ETH"):
        seq = list(rows("fund_" + s + ".csv.gz"))
        times[s] = [int(w["ms"]) for w in seq]
        rates[s] = [(int(w["ms"]), float(w["price"]) * float(w["rate"])) for w in seq]
        check(len(seq) == 6564 and len(set(times[s])) == len(seq), s)
    return prices, flow, marks, rates, times


def replay():
    decisions = make_signals()
    scores, labels = fits("gaps")
    fits("archive")
    prices, flow, marks, rates, times = inputs()
    check(
        decisions.keys() == flow.keys() == marks.keys() == scores.keys(),
        "date mismatch",
    )

    # Per-lot economics. Fees are separate for entry, exit and funding.
    def terms(d, left, right, rate):
        asset, side, t, _ = decisions[d]
        bar_in, entry_cap = prices[d, left]
        bar_out, exit_cap = prices[d, right]
        gross = (bar_out - bar_in) * side
        costs = (bar_in + bar_out) * rate
        a = bisect_right(times[asset], t + left * MINUTE)
        b = bisect_right(times[asset], t + right * MINUTE)
        settles = rates[asset][a:b]
        funding = -side * sum(v for _, v in settles)
        return bar_in, bar_out, min(entry_cap, exit_cap), gross, costs, funding, settles

    previous = []
    x = {r["date"]: r for r in rows("features_gaps.csv.gz")}
    for d, w in labels.items():
        s, u, t, signal = decisions[d]
        check(
            int(scores[d]["decision_ms"]) == t
            and int(scores[d]["judge_ms"]) == t + 241 * MINUTE,
            d,
            "clock",
        )
        check(
            w["asset"] == s and int(w["side"]) == u and int(w["dual"]) == flow[d],
            d,
            "timing",
        )
        for key, k in [("4", 241), ("early", 242), ("8", 481)]:
            p, q, _, gross, costs, fund, _ = terms(d, 1, k, 0.0008)
            close(p, w["entry_px_" + key], d, key)
            close(q, w["exit_px_" + key], d, key)
            close(10000 * (gross - costs + fund) / p, w["net_bp_" + key], d, key)
        close(float(w["net_bp_8"]) - float(w["net_bp_early"]), w["inc_bp"], d, "F")
        if len(previous) >= 40:
            close(statistics.fmean(previous[-40:]), x[d]["prev40"], d, "history")
        else:
            check(not x[d]["prev40"], d, "warmup")
        previous.append(float(w["net_bp_4"]))
    legs = {}
    for file in ("model_trades", "raw_trades"):
        for r in rows(file + ".csv.gz"):
            if r["data"] == "gaps":
                key = r["period"], r["rule"], r["date"]
                check(key not in legs, key, "duplicate ticket")
                legs[key] = r
    tested = 0
    count = 0
    checked = set()
    for name in ("raw_runs", "performance"):
        for z in rows(name + ".csv"):
            if z["data"] != "gaps":
                continue
            rule = z["rule"]
            last = rule.split("_")[-1]
            case = z.get("case", "base")
            cost = 0.0016 if case in ("joint", "cost2") else 0.0008
            left = 6 if case in ("joint", "wait6") else 1
            equity = peak = 1000.0
            dd = 0
            pnl = friction = funding = 0.0
            n = wins = ext = 0
            for d, (s, u, t, ref) in decisions.items():
                if not z["start"] <= d < z["stop"]:
                    continue
                if rule.startswith("M2_") and scores[d]["accept"] != "True":
                    continue
                if last.isdigit():
                    end = 60 * int(last) + left
                else:
                    go = flow[d] if last == "dual" else scores[d]["F"] == "True"
                    end = (480 if go else 241) + left
                    ext += int(go)
                p, q, cap, gross, expense, fund, settles = terms(d, left, end, cost)
                minimum = (
                    5
                    if d < "2023-11-02"
                    else 20
                    if s == "ETH"
                    else 100
                    if d < "2026-04-15"
                    else 50
                )
                lots = math.floor(0.6 * equity / ref * 1000 + 1e-10)
                qty = lots * 0.001
                check(lots <= cap and min(p, ref) * qty >= minimum, d, rule, "capacity")
                base = equity - p * qty * cost
                charges = {int((ts - t) // MINUTE): -u * qty * r for ts, r in settles}
                for j in range(left, end):
                    if j in charges:
                        base += charges[j]
                    mark = marks[d][j]
                    cur = base + qty * (u * (mark - p) - cost * mark)
                    if cur > peak:
                        peak = cur
                    else:
                        dd = max(dd, 1 - cur / peak)
                cash = qty * (gross - expense + fund)
                old = equity
                equity += cash
                peak = max(peak, equity)
                dd = max(dd, 1 - equity / peak)
                n += 1
                wins += cash > 0
                pnl += gross * qty
                funding += fund * qty
                friction += expense * qty
                key = z["period"], rule, d
                if case == "base" and key in legs:
                    r = legs[key]
                    checked.add(key)
                    for k, v in dict(
                        want=lots,
                        lots=lots,
                        qty=qty,
                        entry_ms=t + left * MINUTE,
                        exit_ms=t + end * MINUTE,
                        before=old,
                        after=equity,
                        gross=qty * gross,
                        entry_px=p,
                        exit_px=q,
                        funding=qty * fund,
                        friction=qty * (p + q) * 0.0003,
                        commission=qty * (p + q) * 0.0005,
                        net=cash,
                    ).items():
                        close(v, r[k], key, k)
            for k, v in dict(
                net=equity - 1000,
                ending=equity,
                gross=pnl,
                funding=funding,
                commission=friction * 5 / 8,
                friction=friction * 3 / 8,
                mtm_dd=dd,
                trades=n,
                win=wins / n,
                extensions=ext,
            ).items():
                close(v, z[k], name, case, rule, z["period"], k)
            count += 1
            tested += n
    check(checked == legs.keys(), "unverified tickets", len(legs) - len(checked))
    check(count == 191, "scenario count")
    print(
        "B",
        len(decisions),
        "signals,",
        count,
        "account scenarios,",
        tested,
        "executions,",
        len(checked),
        "stored tickets",
    )
    return count


if __name__ == "__main__":
    replay()
