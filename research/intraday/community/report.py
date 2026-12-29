"""Build the offline Chinese comparison from released aggregates only."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T = ROOT / "tables"
RULES = {
    "OPEN_PUSH": "X · 日开突破",
    "OPEN_RETEST": "X · 日开回测",
    "RECLAIM": "X · 低位收回",
    "VALUE": "X · 价值区改编",
    "SPIKE": "X · 量价反转",
    "VW_TREND": "X · 均价顺势",
    "VW_FADE": "X · 均价回归",
    "EMA3": "Reddit · 三小时趋势",
    "HA1": "Reddit · 一分钟合成蜡烛",
    "HA5": "Reddit · 五分钟合成蜡烛",
    "NY_ORB": "Reddit · 纽约突破",
    "MACD15": "视频配文 · MACD",
    "MACD30": "视频配文 · MACD 多头",
    "ST30": "视频配文 · 超级趋势",
    "STM15": "视频配文 · 两项确认",
    "RAY_BB": "作者文章 · 布林反转",
    "RSI2": "Jesse · 短期 RSI",
    "SCALP": "Freqtrade · 超短线",
    "BB60": "开源笔记本 · 一小时回归",
    "SQUEEZE": "TradingView · 挤压动量",
    "UT15": "QuantNomad · 跟踪止损",
    "JOEL": "视频改编 · 原始时序",
    "JOEL_LIVE": "视频改编 · MACD 延一根",
    "ICHIMOKU": "开源脚本 · 一目均衡",
    "TRIPLE": "视频改编 · 三重趋势",
    "PIVOT_VW": "开源脚本 · 枢轴均价",
    "CORAL": "视频改编 · Coral",
    "PRO_STOCH": "视频改编 · 随机指标",
    "EMP_HA": "TradingView · 趋势回调",
}
CORE = list(RULES)[:21]
CASES = {
    "standard": "5 + 1 bp　｜　等 2 秒",
    "gross": "0 + 0 bp　｜　保留资金费",
    "hurdle2": "2 + 0 bp　｜　纯成本门槛",
    "low_fee": "4.5 + 0 bp　｜　折扣情景",
    "bnb": "4.5 + 1 bp　｜　BNB 假设",
    "old_only": "4 + 0 bp　｜　早期佣金",
    "old_bnb": "3.6 + 1 bp　｜　早期折扣",
    "old_bnb_only": "3.6 + 0 bp　｜　早期折扣",
    "old": "4 + 1 bp　｜　历史费率假设",
    "fee_only": "5 + 0 bp　｜　只计佣金",
    "stress": "5 + 7 bp　｜　成本加压",
    "wait10": "5 + 1 bp　｜　等 10 秒",
    "wait120": "5 + 1 bp　｜　等 120 秒",
    "worst_print": "5 + 1 bp　｜　秒内不利价",
    "no_size_limit": "5 + 1 bp　｜　去单秒上限",
}
PERIODS = {
    "late": "2025 年 1 月至 2026 年 11 月",
    "validation": "2024 年",
    "early": "2021 至 2023 年",
    "whole": "2021 年 1 月至 2026 年 11 月",
    "december": "2026 年 12 月 1 至 27 日",
}
METRICS = "final total cagr drawdown stress trades win price paid received fee execution outside_top5 all_in_budget_bp median_minutes signals exposure turnover".split()


def read(name):
    f = T / f"{name}.csv"
    if not f.exists():
        f = f.with_suffix(".csv.gz")
    with (gzip.open if f.suffix == ".gz" else open)(
        f, "rt", encoding="utf-8", newline=""
    ) as stream:
        yield from csv.DictReader(stream)


def numeric(value):
    if not value:
        return None
    x = float(value)
    assert math.isfinite(x)
    return int(x) if x.is_integer() else round(x, 8)


def convert(r, fields):
    return {f: numeric(r[f]) for f in fields.split()}


def rate_window(preview):
    if preview and not (T / "fee_window.csv").is_file():
        return {}
    totals = {}
    for r in read("fee_window"):
        if r["case"] == "regular":
            k = r["symbol"][:3] + "_" + r["rule"]
            totals[k] = dict(**convert(r, "standard turnover"), prior=[])
    start = date(2021, 1, 1)
    first = (date(2023, 6, 1) - start).days
    last = (date(2026, 5, 2) - start).days
    mid = (date(2024, 4, 29) - start).days
    for coin in ("btc", "eth"):
        for suffix in ("", "_extra"):
            for r in read(coin + suffix + "_daily"):
                k = coin.upper() + "_" + r["rule"]
                if r["period"] != "whole" or k not in totals:
                    continue
                q = totals[k]["prior"]
                assert int(r["day"]) == len(q)
                q.append(float(r["turnover"]))
    for z in totals.values():
        assert len(z["prior"]) == 2160 and math.isclose(
            sum(z["prior"]), z["turnover"], abs_tol=0.00001
        )
        turn = 0.0
        samples = []
        for i, v in enumerate(z["prior"]):
            if first <= i <= last:
                samples.append(round(turn * 100))
            turn += v
        z["prior"] = samples
    assert len(totals) == 58 and all(len(z["prior"]) == 1067 for z in totals.values())
    for r in read("fee_window"):
        k = r["symbol"][:3] + "_" + r["rule"]
        z = totals[k]
        factor = 1 if r["case"] == "regular" else 0.9
        for field, i in (("early", 0), ("middle", mid - first), ("late", last - first)):
            saving = (1 - factor) * z["turnover"] * 0.0005 + factor * z["prior"][
                i
            ] * 0.000001
            assert abs(float(r[field]) - z["standard"] - saving) < 0.000002
    return dict(
        byRule=totals, offset=mid - first, first="2023-06-01", size=last - first + 1
    )


def load_performance(preview):
    data = {}

    def add(title, k, p, rule, r, scenario):
        if rule not in RULES or p not in PERIODS or scenario not in CASES:
            return
        assert math.isclose(
            1000 * (1 + float(r["total"])), float(r["final"]), abs_tol=1.0e-6
        )
        name = (p, k, rule)
        if name not in data:
            data[name] = dict(
                asset=k,
                period=p,
                rule=rule,
                start=r["start"],
                stop=r["stop"],
                n=int(r["days"]),
                cases={},
                nav=[],
                bands={},
            )
        node = data[name]
        assert node["start"] == r["start"] and scenario not in node["cases"], (
            title,
            name,
            scenario,
        )
        node["cases"][scenario] = [numeric(r[field]) for field in METRICS]

    for k in ("btc", "eth"):
        for stem in ("", "extra_"):
            for prefix in ("", "dec_"):
                name = prefix + k + "_" + stem
                if preview and not (T / (name + "performance.csv.gz")).exists():
                    continue
                for r in read(name + "performance"):
                    add(name, k.upper(), r["period"], r["rule"], r, r["scenario"])
                for r in read(name + "daily"):
                    j = (r["period"], k.upper(), r["rule"])
                    if j in data:
                        data[j]["nav"].append(round(float(r["nav"]), 2))
    if (T / "old_usdt.csv.gz").is_file() or not preview:
        for r in read("old_usdt"):
            add("old", r["symbol"][:3], r["period"], r["rule"], r, "old")
    if (T / "discount_usdt.csv.gz").is_file() or not preview:
        for r in read("discount_usdt"):
            add("discount", r["symbol"][:3], r["period"], r["rule"], r, r["scenario"])
    if (T / "uncertainty_extended.csv").is_file() or not preview:
        for r in read("uncertainty_extended"):
            if r["benchmark"] == "cash":
                d = data["late", r["asset"], r["rule"]]
                d["bands"][r["block"]] = convert(r, "lower upper simultaneous_lower")
    if (T / "uncertainty_whole.csv").is_file() or not preview:
        for r in read("uncertainty_whole"):
            d = data["whole", r["asset"], r["rule"]]
            d["bands"][r["block"]] = convert(r, "lower upper simultaneous_lower")
    for d in data.values():
        assert len(d["nav"]) == d["n"]
        assert abs(d["nav"][-1] - d["cases"]["standard"][0]) < 0.006
        if not preview:
            assert (
                {"30", "90"} == set(d["bands"])
                if d["period"] in ("late", "whole")
                else not d["bands"]
            )
            assert set(d["cases"]) == set(CASES) - (
                {"old", "bnb", "old_bnb", "old_bnb_only", "old_only"}
                if d["period"] == "december"
                else set()
            )
    if not preview:
        assert len(data) == len(RULES) * 2 * len(PERIODS)
    return list(data.values())


def venue():
    by = {}
    for r in read("venue_snapshot"):
        if r["rule"] not in CORE:
            continue
        x = convert(r, "trades final total stress excluding_best5 h1 h2")
        by[r["asset"], r["rule"], r["venue"]] = dict(
            asset=r["asset"], rule=r["rule"], venue=r["venue"], matrix={}, **x
        )
    for r in read("no_print_priced"):
        x = by[r["asset"], r["rule"], r["venue"]]
        x["matrix"][r["charge"]] = numeric(r["total"])
        if r["original"] == "True":
            assert x["total"] == numeric(r["total"])
    assert len(by) == 126 and all(
        set(x["matrix"]) == {"0", "4", "5"} for x in by.values()
    )
    return list(by.values())


def same_time():
    """Keep cost samples and two-venue cash accounts separate."""
    fees = []
    for name in ("pulse", "depth_history"):
        for r in read(name):
            keys = ("clock", "asset", "amount", "side", "depth", "max_age", "symbol")
            fields = "requested observed matched own fee net_bp_mean cross_bp_mean cheaper_blocks blocks"
            fees.append({k: r[k] for k in keys} | convert(r, fields))
    assert len(fees) == 288
    accounts = []
    names = "touch sent rounds one_leg miss wins net one_leg_net".split()
    for window in ("history", "field"):
        totals = {}
        for r in read(f"pair_{window}_accounts"):
            k = r["asset"], r["case"], r["threshold"]
            block = totals.setdefault(k, {name: [] for name in names})
            for name in names:
                block[name].append(float(r[name]))
        for (symbol, mode, limit), block in totals.items():
            n = len(block["net"])
            assert n == (11 if window == "history" else 1)
            accounts.append(
                dict(
                    window=window,
                    asset=symbol,
                    mode=mode,
                    threshold=limit,
                    **{
                        name: numeric(str(math.fsum(entries)))
                        for name, entries in block.items()
                    },
                )
            )
    assert len(accounts) == 60
    return dict(fees=fees, paired=accounts)


def maker():
    fields = "reject_pct complete_rate paired_rate saved_bp saved_miss_bp move_fill_bp move_miss_bp"
    return [
        dict(
            group=r["group"],
            model=r["model"],
            amount=r["amount"],
            depth=r["depth"],
            **convert(r, fields),
        )
        for r in read("maker")
    ]


def other():
    fields = "positive median max final_median"
    return [
        dict(
            floor=r["floor"],
            delay=r["delay"],
            reference=r["reference"],
            bps=r["bps"],
            **convert(r, fields),
        )
        for r in read("legacy_groups")
        if r["period"] == "late"
    ]


def observed(preview):
    filename = "public_role_costs"
    if preview and not (T / f"{filename}.csv").exists():
        return []
    out = []
    for r in read(filename):
        if r["period"] == "pooled" and r["sample"] == "intraday":
            fields = "observations unique realized_positive positive_before_fee fee_p50 fee_ex_builder_p50 liquidated"
            out.append(
                dict(
                    asset=r["asset"],
                    role=r["role"],
                    size=r["size"],
                    **convert(r, fields),
                )
            )
    assert not any(t["observations"] < 20 for t in out)
    return out


def posting(preview):
    def available(stem):
        return not preview or (T / f"{stem}_performance.csv.gz").is_file()

    if not available("post"):
        return []
    table = {}
    for stem in ("post", "through", "candidate"):
        if not available(stem):
            continue
        for r in read(stem + "_performance"):
            mode = r["scenario"]
            if mode not in (
                "active",
                "posted",
                "stress",
                "taker_rate",
                "signed_second",
                "signed_ms",
                "fees_2_5",
            ):
                continue
            key = (r["symbol"], r["rule"], r.get("period", "held"))
            numbers = convert(r, "trades final total outside_top5 stress")
            if mode != "active":
                numbers.update(convert(r, "submitted rested first_penetration"))
                assert (
                    numbers["trades"]
                    <= numbers["first_penetration"]
                    <= numbers["rested"]
                    <= numbers["submitted"]
                )
            group = table.setdefault(key, {})
            if mode in group:
                assert group[mode] == numbers
            group[mode] = numbers
    assert len(table) == 232 + 2 * available("candidate")
    return [
        dict(symbol=s, rule=rule, period=p, cases=x)
        for (s, rule, p), x in table.items()
    ]


def continuation():
    # Fix entry criteria by address-contract. The first-entrance and January
    # subpanels have different denominators. Do not mix them with address-months.
    half = {(r["asset"], r["group"]): r for r in read("public_half")}
    result = []
    for r in read("public_continuity"):
        if r["case"] != "registered":
            continue
        size = "small" if r["group"] == "small" else "all"
        h = half[(r["asset"], size)]
        result.append(
            dict(
                asset=r["asset"],
                size=size,
                **convert(
                    r,
                    "n prior_positive prior_other repeat_positive newly_positive winners_share others_share inactive holm",
                ),
                **convert(h, "initial active positive both stopped any_liquidated"),
            )
        )
    assert len(result) == 4 and min(t["initial"] for t in result) >= 20
    return result


def follower():
    series = {}
    for r in read("transfer_performance"):
        key = r["asset"], r["venue"], r["band"], int(r["horizon"])
        series.setdefault(key, {})[r["scenario"]] = convert(r, "total stress trades")
    assert len(series) == 36 and all(len(v) == 5 for v in series.values())
    return [
        dict(asset=a, venue=v, band=b, horizon=h, values=metrics)
        for (a, v, b, h), metrics in series.items()
    ]


def latency(preview):
    if preview and not (T / "timing_live.csv.gz").exists():
        return dict(bars=[], costs=[])
    early = []
    costs = []
    fields = "active native added all_exact close_exact mixed_exact mixed_close"
    for r in read("early_bars"):
        if r["clock"] == "central":
            early.append(
                dict(symbol=r["symbol"], ms=r["wait_ms"], **convert(r, fields))
            )
    fields = "eligible wanted priced same both dual_decision changed positive sum_net sum_stress entry_saved sum_difference"
    for r in read("timing_live"):
        costs.append(
            dict(
                symbol=r["symbol"],
                policy=r["policy"],
                method=r["signal"],
                outbound=r["outbound_ms"],
                depth=r["depth"],
                **convert(r, fields),
            )
        )
    assert len(early) == 66 and len(costs) == 440
    return dict(bars=early, costs=costs)


def order_timing(preview):
    if preview and not (T / "timing_guard.csv.gz").exists():
        return []
    by = {}
    fields = (
        "eligible same opposite a_only_quiet b_only_quiet a_only_unpriced "
        "b_only_unpriced same_a_net same_b_net a_only_quiet_net b_only_quiet_net "
        "a_only_unpriced_net b_only_unpriced_net a_n b_n a_net b_net"
    ).split()
    for r in read("timing_guard"):
        k = r["clock"], r["signal"], r["policy"]
        group = by.setdefault(k, {c: [] for c in fields})
        for f in fields:
            group[f].append(float(r[f]))
    assert len(by) == 40
    return [
        dict(
            clock=c,
            signal=s,
            policy=p,
            **{f: numeric(str(math.fsum(v))) for f, v in group.items()},
        )
        for (c, s, p), group in by.items()
    ]


def received_accounts(preview):
    if preview and not (T / "observed_performance.csv.gz").exists():
        return []
    key = ("symbol", "rule", "scenario")
    paths = {}
    for r in read("observed_performance"):
        fields = "signals extra lost blocked under_min no_book invalid too_thin partial trades incomplete gross funding fee execution net"
        k = tuple(r[c] for c in key)
        assert k not in paths
        paths[k] = dict(zip(key, k, strict=True)) | convert(r, fields) | {"ledger": []}
    assert len(paths) == 11 * 4 * 8
    for r in read("observed_trades"):
        k = tuple(r[c] for c in key)
        fields = (
            "decision known send entry exit side units want fee funding before after"
        )
        paths[k]["ledger"].append(dict(reason=r["reason"], **convert(r, fields)))
    assert all(len(p["ledger"]) == p["trades"] for p in paths.values())
    return list(paths.values())


def provenance():
    source = {}
    for r in read("strategy_index"):
        key = r["asset"] + "_" + r["rule"]
        assert key not in source and r["title"] == RULES[r["rule"]]
        assert r["link"].startswith("https://")
        assert not r["related"] or r["related"].startswith("https://")
        source[key] = dict(
            **{
                k: r[k]
                for k in ("asof", "pub_start", "idea", "link", "related", "platform")
            },
            **convert(r, "pub_days pub_trades pub_total"),
        )
    assert len(source) == 58
    return source


def goals():
    compare = {}
    for z in read("stake_performance"):
        if z["scenario"] != "standard":
            continue
        key = (z["symbol"], z["rule"], z["period"], z["budget"])
        compare[key] = convert(z, "final cagr stress trades")
    out = []
    for r in read("target_bounds"):
        if r["block"] != "30":
            continue
        data = compare[r["symbol"], r["rule"], r["period"], r["budget"]]
        assert math.isclose(data["cagr"], float(r["annual"]), abs_tol=1.0e-7)
        out.append(
            dict(
                asset=r["symbol"][:3],
                rule=r["rule"],
                period=r["period"],
                budget=int(r["budget"]),
                **data,
                **convert(r, "annual_turnover need50 need100"),
            )
        )
    assert len(out) == 232
    return out


def fast_windows():
    """Keep markout intervals separate from capacity-limited trade economics."""
    prices = {
        (r["asset"], r["period"], r["delay"]): r
        for r in read("clock_prices")
        if r["period"] in ("whole", "published")
    }
    books = list(read("clock_book"))
    out = []
    for r in read("clock_interval"):
        if r["block"] != "30" or not r["series"].startswith("delay"):
            continue
        a, p, d = r["asset"], r["period"], r["series"][5:]
        m = prices[a, p, d]
        assert math.isclose(
            float(m["first_gross_bp"]), float(r["mean_bp"]), abs_tol=1.0e-9
        )
        b = [
            z
            for z in books
            if z["asset"] == a
            and z["delay"] == d
            and (p == "whole" or z["day"] >= "2026-07-21")
        ]
        n = sum(int(z["matched"]) for z in b)
        avg = math.fsum(float(z["net_after_5bp"]) * int(z["matched"]) for z in b) / n
        out.append(
            dict(
                asset=a,
                period=p,
                delay=int(d),
                n=n,
                book=round(avg, 6),
                **convert(r, "mean_bp lower_bp upper_bp"),
                **convert(m, "priced filled filled_net_bp break_even_per_side_bp"),
            )
        )
    assert len(out) == 16
    return out


def events():
    data = []
    for r in read("byforce_history"):
        if r["delay"] == "infeasible":
            continue
        data.append(
            dict(
                provider=r["provider"],
                asset=r["asset"],
                rule=r["rule"],
                depth=r["depth"],
                delay=r["delay"],
                **convert(
                    r, "signals paired active mid gross net net_lo net_hi stress"
                ),
            )
        )
    assert len(data) == 96
    return data


def same_day_events():
    records = []
    for source, window in (
        ("snapshot_field", "13:00–21:00"),
        ("byforce_field", "16:40–20:40"),
    ):
        for r in read(source):
            if r["delay"] == "infeasible":
                continue
            records.append(
                dict(
                    window=window,
                    provider=r.get("provider", "Binance"),
                    asset=r["asset"],
                    rule=r["rule"],
                    depth=r["depth"],
                    delay=r["delay"],
                    **convert(r, "signals paired wins mid gross net stress"),
                )
            )
    assert len(records) == 144
    return records


def execution_panels(preview):
    def optional(name):
        if preview and not any(
            (T / (name + suffix)).exists() for suffix in [".csv", ".csv.gz"]
        ):
            return []
        return list(read(name))

    touch = [
        dict(
            symbol=r["symbol"],
            rule=r["rule"],
            scene=r["scenario"],
            **convert(r, "final stress trades fee outside_top5"),
        )
        for r in read("touch_performance")
    ]
    macro = [
        [
            r["asset"],
            r["rule"],
            r["clock"],
            r["hold"],
            r["period"],
            r["scenario"],
            *(numeric(r[c]) for c in "trades final stress outside_top5".split()),
        ]
        for r in read("macro_performance")
    ]
    assert len(touch) == 696 and len(macro) == 1596
    rank = [
        dict(
            group=r["portfolios"],
            period=r["window"],
            **convert(
                r,
                "groups benchmark above positive p05 p25 median p75 p95 pre_later_spearman",
            ),
        )
        for r in read("rank_distribution")
    ]
    choices = sorted(read("rank_triplets"), key=lambda r: float(r["pre"]))
    assert len(choices) == 5984 and len(rank) == 9
    points = [
        [round(float(r["pre"]) * 10000), round(float(r["later"]) * 10000)]
        for r in choices
    ]
    pick = [i for i, r in enumerate(choices) if r["source"] == "True"]
    assert len(pick) == 1
    replay = [
        dict(
            feed=r["feed"],
            period=r["period"],
            lag=r["lag"],
            scene=r["scenario"],
            **convert(
                r,
                "entered final cagr stress gross funding fees impact outside_top5 unresolved",
            ),
        )
        for r in optional("rank_second_performance")
    ]
    clocks = [
        dict(
            group=r["group"],
            lag=r["lag"],
            outbound=r["outbound"],
            **convert(
                r,
                "n visible recognized lower upper revised visible_revised first_n first_p50",
            ),
        )
        for r in optional("premium_visibility")
    ]
    shifts = [
        dict(
            feed=r["feed"],
            period=r["period"],
            lag=r["lag"],
            top_asset=r["top_asset"],
            credit_asset=r["biggest_credit"],
            **convert(
                r,
                "zero pay_only less_top less_credit_asset worst best stress_low stress_high count affected",
            ),
        )
        for r in optional("rank_shift")
    ]
    for item in shifts:
        for key in ("top_asset", "credit_asset"):
            assert item[key].rstrip("@").isalnum()
    extra = [
        dict(
            group=r["group"],
            lag=r["lag"],
            interval=r["interval"],
            outbound=r["outbound"],
            **convert(
                r,
                "n recognized lower upper revised visible_revised visible_switch recognized_switch",
            ),
        )
        for r in optional("premium_extra")
    ]
    variants = [
        dict(
            span=r["period"],
            scope=r["coverage"],
            kind=r["scenario"],
            **convert(r, "intended entries final outside_top5 stress_dd"),
        )
        for r in optional("premium_grid_performance")
    ]
    changes = [
        dict(
            span=r["period"],
            kind=r["scenario"],
            **convert(r, "eligible overlap missed switched added unpaired_ref unknown"),
        )
        for r in optional("premium_grid_counts")
    ]
    room = {
        (r["feed"], r["lag"], r["period"], r["fraction"]): r
        for r in optional("rank_margin")
    }
    capacity = []
    for f, source in [
        ("5", "rank_second_performance"),
        ("25", "rank_budget_performance"),
    ]:
        for r in optional(source):
            if r["scenario"] != "net" or r["period"] not in ("whole", "late"):
                continue
            k = r["feed"], r["lag"], r["period"], f
            if preview and k not in room:
                continue
            risk = room[k]
            capacity.append(
                dict(
                    feed=k[0],
                    lag=k[1],
                    period=k[2],
                    fraction=f,
                    **convert(
                        r,
                        "entered partial final cagr stress peak_ratio turnover outside_top5 unresolved",
                    ),
                    weakest=risk["identity"],
                    **convert(risk, "shock one_days"),
                )
            )
    bands = [
        dict(
            fraction=r["fraction"],
            feed=r["source"],
            lag=r["lag"],
            period=r["period"],
            block=r["block"],
            **convert(
                r, "estimate simultaneous_lower simultaneous_upper p_individual p_joint"
            ),
        )
        for r in optional("rank_family_bands")
        if r["source"] != "minute"
    ]
    december = [
        dict(
            feed=r["feed"],
            fraction=r["fraction"],
            **convert(r, "entered partial final funding stress turnover outside_top5"),
        )
        for r in optional("rank_dec_performance")
    ]
    restart = []
    for f in ("5", "25"):
        for r in optional("rank_launch_" + f + "_performance"):
            restart.append(
                dict(
                    feed=r["feed"],
                    fraction=f,
                    lag=r["lag"],
                    start=r["start"],
                    period=r["period"],
                    **convert(
                        r,
                        "entered partial days final gross funding cagr stress outside_top5 unresolved",
                    ),
                )
            )
    restart_bands = [
        dict(
            fraction=r["fraction"],
            feed=r["source"],
            lag=r["lag"],
            period=r["period"],
            block=r["block"],
            **convert(
                r,
                "estimate simultaneous_lower simultaneous_upper p_individual p_joint p_across_windows",
            ),
        )
        for r in optional("rank_launch_bands")
        if r["source"] != "minute"
    ]
    assert len(restart) == 90 or (preview and not restart)
    assert len(restart_bands) == 180 or (preview and not restart_bands)
    assert len(capacity) == 60 or (preview and not capacity)
    assert len(bands) == 120 or (preview and not bands)
    assert len(december) == 6 or (preview and not december)
    assert len(extra) == 60 or (preview and not extra)
    assert len(shifts) == 30 or (preview and not shifts)
    assert (len(variants) == 16 and len(changes) == 8) or (preview and not variants)
    assert len(replay) == 300 or (preview and not replay)
    assert len(clocks) == 36 or (preview and not clocks)
    return dict(
        touch=touch,
        macro=macro,
        ranks=rank,
        points=points,
        pick=pick[0],
        replay=replay,
        premiums=clocks,
        shifts=shifts,
        extra=extra,
        variants=variants,
        changes=changes,
        capacity=capacity,
        bands=bands,
        december=december,
        restart=restart,
        restartBands=restart_bands,
    )


def render(preview=False):
    bundle = dict(
        rules=RULES,
        provenance=provenance(),
        core=CORE,
        metrics=METRICS,
        cases=CASES,
        periods=PERIODS,
        accounts=load_performance(preview),
        windowFees=rate_window(preview),
        venues=venue(),
        sameTime=same_time(),
        queues=maker(),
        posting=posting(preview),
        observed=observed(preview),
        continuity=continuation(),
        transfer=follower(),
        latency=latency(preview),
        received=received_accounts(preview),
        timingGroups=order_timing(preview),
        clocks=fast_windows(),
        force=events(),
        fieldForce=same_day_events(),
        trace=[
            convert(r, "wait_ms official received later support close volume condition")
            for r in read("observed_missed")
        ],
        tests=execution_panels(preview),
        goals=goals(),
        legacy=other(),
        preview=preview,
    )
    content = json.dumps(
        bundle, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    markup = (ROOT / "viewer.html.in").read_text(encoding="utf-8")
    assert markup.count("@@RESULTS@@") == 1
    return markup.replace("@@RESULTS@@", content)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--preview", action="store_true")
    args = cli.parse_args()
    base = ROOT / "cache" / "preview" if args.preview else T
    base.mkdir(exist_ok=True, parents=True)
    file = base / "report.html"
    output = render(args.preview)
    if args.check:
        assert file.read_text(encoding="utf-8") == output
    else:
        file.write_text(output, encoding="utf-8")
    print(file.name, len(output.encode()))
