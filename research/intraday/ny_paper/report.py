"""Generate a read-only offline HTML and CSV/JSON snapshot of NY8 paper results."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

from execution import MODELS
from foundation import (
    F,
    M,
    ROOT,
    SPEC,
    Store,
    encode,
    now,
    stamp,
    require,
    decision,
    target,
    START,
)
from ledger import accounts, mark, states_at
from monitor import live_legs, posted, realtime_marks, pending
from verify import audit
from window import prefix, get_legs


def group_stats(days, group="all", kind="all"):
    """Average retries within each leg, legs within day, and then days equally."""
    daily = {"volume_error": [], "cost_error_bp": []}
    differing = {"volume_error": 0, "cost_error_bp": 0}
    samples = direct = extras = 0
    for d in days:
        if not d["closed"] or d["group"] not in ("major", "fallback"):
            continue
        if group != "all" and d["group"] != group:
            continue
        pairs = [v for v in d["legs"] if v.get("matched")]
        # Incomplete evidence for any actual IOC invalidates that day for review.
        if not pairs or not all(v["matched"]["quantity_valid"] for v in pairs):
            continue
        included = [
            v
            for v in pairs
            if kind == "all" or kind == ("entry" if v["opening"] else "exit")
        ]
        if not included:
            continue
        samples += len(included)
        direct += d["group"] == "major"
        extras += d["group"] == "fallback"
        for key in daily:
            usable = [v for v in included if key in v["matched"]]
            if not usable:
                continue
            by_leg = defaultdict(list)
            for v in usable:
                by_leg[v["opening"]].append(v["matched"][key])
            daily[key].append(
                {
                    m: mean(mean(p[m] for p in members) for members in by_leg.values())
                    for m in MODELS[1:]
                }
            )
            field = "rates" if key == "volume_error" else "cost_bp"
            differing[key] += int(
                any(
                    abs(v["matched"][field]["MINUTE"] - v["matched"][field]["FLOW"])
                    > 1e-10
                    for v in usable
                )
            )
    summary = dict(orders=samples, major=direct, fallback=extras)
    for key, rows in daily.items():
        enough = len(rows) >= F["review_paired_days"] and differing[key] > 0
        means = {m: mean(x[m] for x in rows) for m in MODELS[1:]} if rows else {}
        closer = None
        if enough and abs(means["MINUTE"] - means["FLOW"]) > 1e-10:
            closer = min(means, key=means.get)
        summary[key] = dict(
            days=len(rows), different=differing[key], mae=means, closer=closer
        )
    return summary


def concise_leg(s, root, z):
    t = z["t"]
    frame = s.get(f"{root}/frame/{t}") or {}
    obs = s.get(f"{root}/obs/{t}") or {}
    out = dict(
        **z,
        clock={k: v for k, v in frame.get("clock", {}).items() if k != "observations"},
        trades=(obs.get("rest") or obs.get("websocket") or {}).get("count"),
        web_check=obs.get("ws_equals_rest"),
        bar_check=(obs.get("rest") or {}).get("matches"),
        control_error=obs.get("error") or obs.get("trade_error"),
    )
    return out


def curve(trades, levels):
    series = {}
    for m, tr in trades.items():
        data = {v["t"]: [v["cash"], 0] for v in tr["moves"]}
        for t, x in states_at(tr, levels):
            data[t] = [x["nav"], x["exposure"]]
        last_by_minute = {}
        for t in sorted(data):
            last_by_minute[t // M] = [t, round(data[t][0], 6)]
        series[m] = list(last_by_minute.values())
    return series


def snapshot(s, day, replay):
    key = str(day)
    root = prefix(day)
    started = s.get("start/" + key)
    capital = started["capital"]
    choice = s.get("decision/" + key) or {}
    choice_reason = choice.get("reason", "pending")
    final = s.get("result/" + key)
    tick = choice.get("selected")
    profile = (s.get("rank/" + key) or {}).get("rows", [])
    dates = dict(signal=decision(day), entry=target(day), exit=target(day, True))
    d = dict(
        day=key,
        capital=capital,
        closed=bool(final),
        group=choice_reason,
        ticket=tick,
        final=final,
        finished=choice.get("finished"),
        ratio=choice.get("ratio"),
        legs=[],
        timing=dates,
        audit=replay,
        universe=len(profile),
        signal=choice.get("signal", {}).get("scored", []),
    )
    if not tick:
        return d
    all_legs = live_legs(s, root, dates["entry"])
    legs = [concise_leg(s, root, z) for z in all_legs]
    funds = posted(s, root)
    results = accounts(capital, tick, all_legs, funds)
    levels = realtime_marks(s, root, True)
    last = s.get("live_mark") or {}
    if not final and last.get("root") == root and last.get("last"):
        k = last["last"]
        if not levels or k["E"] > levels[-1][0]:
            levels.append((k["E"], k["p"]))
    if levels:
        d.update(
            last=levels[-1],
            history=curve(results, levels),
            stale=not final and now() - levels[-1][0] > 10000,
            marks=len(levels),
        )
    for m, tr in results.items():
        if levels and tr["qty"]:
            tr["marked"] = mark(tr, levels[-1][1])
        if final:
            tr["balance"] = final["closing"][m]
        else:
            tr["balance"] = tr.get("marked", {}).get(
                "nav", tr["cash"] if not tr["left"] else None
            )
    if final:
        due = final["pending"]
    else:
        due = pending(s, root, dates["entry"], now())
    shadow = choice.get("shadow")
    if shadow:
        path = prefix(day, True)
        d["shadow"] = dict(
            symbol=shadow["symbol"],
            legs=[concise_leg(s, path, v) for v in get_legs(s, path)],
        )
    d.update(legs=legs, accounts=results, funds=funds, pending=due)
    return d


def build(s):
    checked = audit(s)
    days = [snapshot(s, date.fromisoformat(d["day"]), d) for d in checked["sessions"]]
    require(days, "no paper session")
    active = s.get("health") or {}
    stamp_now = now()
    heartbeat = s.get("status")
    stats = {
        f"{g}-{k}": group_stats(days, g, k)
        for g in ("all", "major", "fallback")
        for k in ("all", "entry", "exit")
    }
    missing = []
    day = START
    while day < date.fromisoformat(days[-1]["day"]):
        if day.weekday() in F["weekdays"] and not s.get(f"start/{day}"):
            missing.append(str(day))
        day += timedelta(days=1)
    return dict(
        generated=stamp_now,
        experiment=F["id"],
        spec=SPEC,
        review=F["review_paired_days"],
        days=days,
        missing=missing,
        stats=stats,
        stage=active.get("stage"),
        heartbeat=heartbeat and stamp_now - heartbeat["at"] < 45000,
    )


def write_csv(path, summary):
    columns = [
        "纽约日期",
        "类型",
        "合约",
        "UTC计划分钟",
        "开平",
        "基准",
        "状态",
        "方向",
        "意向数量",
        "成交数量",
        "成交比例",
        "成交价",
        "成交额USDT",
        "佣金USDT",
        "额外摩擦USDT",
        "起点中价",
        "综合成本bp",
        "数量绝对误差_比例",
        "成本绝对误差bp",
        "数量可比",
        "成本可比",
        "报价年龄ms",
        "断流或拒绝",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(columns)
        for day in summary["days"]:
            for leg in day["legs"]:
                if not leg.get("matched"):
                    continue
                pair = leg["matched"]
                actual = leg["orders"]["BOOK"]
                step = day["ticket"]["info"]["step"]
                for m, x in dict(BOOK=actual, **pair["refs"]).items():
                    skip = x["status"] == "missing"
                    w.writerow(
                        [
                            day["day"],
                            day["group"],
                            day["ticket"]["symbol"],
                            stamp(leg["t"]),
                            "开" if leg["opening"] else "平",
                            m,
                            x["status"],
                            "买" if x["side"] > 0 else "卖",
                            x["intent"] * step,
                            None if skip else x["qty"],
                            None
                            if skip or not x["intent"]
                            else x["lots"] / x["intent"],
                            x["price"],
                            None if skip else x["notional"],
                            None if skip else x["commission"],
                            None if skip else x["extra"],
                            actual.get("midpoint"),
                            pair.get("cost_bp", {}).get(
                                m, actual.get("quote_cost_bp") if m == "BOOK" else None
                            ),
                            pair.get("volume_error", {}).get(m),
                            pair.get("cost_error_bp", {}).get(m),
                            pair["quantity_valid"],
                            pair["cost_valid"],
                            actual.get("order_age") if m == "BOOK" else None,
                            x.get("problem"),
                        ]
                    )


def export(s, out):
    summary = build(s)
    out.mkdir(parents=True, exist_ok=True)
    require(
        out.resolve() != s.home and s.home not in out.resolve().parents,
        "write reports outside state",
    )
    content = encode(summary)
    source = (ROOT / "viewer.html").read_text()
    require(source.count("/*SNAPSHOT*/") == 1, "viewer placeholder")
    page = source.replace("/*SNAPSHOT*/", content.decode().replace("<", r"\u003c"))
    (out / "ny8.html").write_text(page)
    (out / "ny8.json").write_bytes(content)
    write_csv(out / "ny8.csv", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    require(args.state.is_dir(), "missing input")
    doc = export(Store(args.state), args.out)
    print(doc["days"][-1]["day"], doc["stage"], "review", doc["stats"]["all-all"])
