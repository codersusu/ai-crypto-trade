"""Build the portable Chinese viewer directly from the published CSV tables."""

import csv
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE / "tables"
LABELS = {
    "LIQ": (
        "强平反转",
        "收到同向强平快照，且过去 15 分钟涨跌至少 1% 时反向。仅覆盖每月首日。",
    ),
    "FLOW": (
        "主动订单流",
        "每四小时比较过去一小时主动买卖额失衡，做多最强三只，做空最弱三只。",
    ),
    "ABSORB": (
        "主动流与价格背离",
        "放量，主动买卖明显偏向一侧而价格相反时，跟随价格。",
    ),
    "DROP": ("减仓反转", "观察滞后十分钟的量价冲击，未平仓数量下降至少 1% 时反转。"),
    "BUILD": ("增仓延续", "观察滞后十分钟的量价冲击，未平仓数量增长至少 1% 时顺势。"),
    "OI_CTRL": (
        "持仓量对照",
        "同样的量价冲击和合格持仓量记录，不限制持仓量变化方向，做反转。",
    ),
    "MOM": ("横截面动量", "每四小时按过去四小时涨幅排序，买强卖弱。"),
    "REV": ("横截面反转", "与横截面动量使用相同的入选币种，方向反过来。"),
    "SHOCK": (
        "放量冲击反转",
        "过去 15 分钟绝对涨跌至少 1.5%，成交额至少为此前基准的三倍时反向。",
    ),
    "DISLOC": (
        "冲击与溢价偏离",
        "放量冲击时，要求永续溢价同步偏离至少 15 bp，再做反转。",
    ),
    "LAG": ("龙头带动", "当 BTC 和 ETH 同向急动，跟随龙头交易反应不足的三只其他币种。"),
    "FUND": (
        "资金费结算后回补",
        "已知实际结算费率绝对值至少 10 bp，等待至少 15 分钟后做支付方方向。",
    ),
    "BASIS": (
        "永续溢价收敛",
        "过去 15 分钟平均溢价绝对值至少 30 bp，交易价格向指数收敛的方向。",
    ),
    "ML": (
        "梯度提升预测",
        "仅使用 2021 至 2023 年训练的固定模型，预测绝对涨跌超过 30 bp 才入选。",
    ),
}
PERIODS = ("whole", "validation", "late")
STRESS = ("min_margin", "two_min", "all_min", "one_min")
ECON = (
    "reference",
    "execution",
    "taker",
    "half_spread",
    "slippage",
    "receipts",
    "payments",
    "terminal",
    "net",
)
DATES = (
    "full_cagr",
    "validation",
    "late",
    "full_dd",
    "late_dd",
    "restart_median",
    "restart_best",
    "late_joint",
    "lower30",
    "upper30",
    "lower90",
    "upper90",
    "late_net_bp",
    "restarts",
    "restart_positive",
    "minutes",
)


def overview(folder, items):
    """Static, script-free GitHub view of four actual account reruns."""
    from html import escape

    columns = [
        ("first0", "首价 · 免显式成本"),
        ("first5", "首价 · 每边 5 bp"),
        ("first12", "首价 · 每边 12 bp"),
        ("adverse12", "不利价 · 每边 12 bp"),
    ]
    n = len(items)
    rules = [k for k in LABELS if k in items]
    assert len(rules) == n
    prices = {k: items[k]["periods"]["late"]["prices"] for k in rules}
    wins = [sum(prices[k][f] > 0 for k in rules) for f, _ in columns]
    ink = "#182b3d"
    muted = "#445a6b"
    h = 291 + 40 * n
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{h}" viewBox="0 0 1200 {h}" role="img" aria-labelledby="title description">',
        '<title id="title">后段年化收益与成交假设</title>',
        '<desc id="description">每行代表一个策略。在分钟首价逐步扣除每边成本，最后加入不利成交差。每格短线左负右正，刻度相同。所有账户在每边 12 个基点时亏损。</desc>',
        '<g font-family="Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif">',
    ]

    def box(x, y, w, b, c):
        parts.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{b}" fill="{c}"/>'
        )

    def word(x, y, s, size=18, color=ink, weight=400, anchor="start", number=False):
        font = ' font-family="DejaVu Sans, Arial, sans-serif"' if number else ""
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}"{font}>{escape(s)}</text>'
        )

    box(0, 0, 1200, h, "#ffffff")
    box(0, 0, 1200, 6, "#115c68")
    word(30, 53, "不同成交假设下的年化收益", 32, weight=700)
    word(1170, 50, "2025-01-01  —  2026-11-30    /    699 天", 19, muted, anchor="end")
    word(
        30,
        94,
        "初始权益 1,000 USDT，每列独立重算仓位、成交与资金费。短横条以竖线为零，向左亏损，向右盈利。",
        19,
        muted,
    )
    end = 198 + 40 * n
    box(24, 118, 1152, 77, "#edf3f7")
    box(944, 118, 232, 77, "#dbece8")
    word(40, 151, "规则", 20, weight=700)
    word(40, 180, "盈利账户数", 17, muted)
    for i, k in enumerate(rules):
        y = 198 + 40 * i
        if not i % 2:
            box(24, y, 1152, 40, "#f6f8fa")
        word(40, y + 27, k, 17, muted, 700, number=True)
        short = {"ABSORB": "主动流背离", "FUND": "结算后回补"}
        word(140, y + 27, short.get(k, items[k]["label"]), 18)
    for j, (f, t) in enumerate(columns):
        x = 257 + 229 * j
        word(x + 114, 151, t, 20, ink, 700, "middle")
        word(x + 114, 180, f"{wins[j]} / {n}", 17, muted, 700, "middle", True)
        axis = x + 65
        box(axis - 0.65, 198, 1.3, 40 * n, "#879aa8")
        for i, k in enumerate(rules):
            y = 198 + 40 * i
            v = prices[k][f]
            assert abs(v) < 0.36
            w = max(0.7, abs(v) * 156)
            col = "#077965" if v > 0 else "#bd4f39"
            label = f"{v:+.2%}".replace("-", "−")
            box(axis if v > 0 else axis - w, y + 14, w, 12, col)
            word(
                x + 212,
                y + 27,
                label,
                18,
                "#006d5c" if v > 0 else "#963924",
                700 if j == 3 else 400,
                "end",
                True,
            )
    box(24, end + 4, 1152, 1, "#b6c4ce")
    word(
        31,
        end + 37,
        "不利价取成交分钟首笔与成交均价中较差者。最后一列计入每边手续费 5 bp、半价差 2 bp 和附加滑点 5 bp。",
        18,
        muted,
    )
    word(
        31,
        end + 69,
        "最低下单额会使权益跌破约 500 USDT 的账户长期空仓。强平反转仅覆盖每月第一天。首价与成交均价无法预先锁定。",
        17,
        muted,
    )
    parts.append("</g></svg>")
    (folder / "costs.svg").write_text("\n".join(parts) + "\n")


def build(folder=TABLE):
    def read(name):
        p = folder / name
        fn = gzip.open if name.endswith(".gz") else open
        with fn(p, "rt", encoding="utf-8", newline="") as src:
            yield from csv.DictReader(src)

    def numbers(rec, keys):
        return {k: round(float(rec[k]), 8) if rec.get(k) else None for k in keys}

    items = {}
    for x in read("decision.csv"):
        n = x["rule"]
        label, desc = LABELS[n]
        items[n] = dict(
            n=n,
            label=label,
            desc=desc,
            summary=numbers(x, DATES),
            passed=x["numerical_gates"] == "True",
            periods={},
        )
    for x in read("scenarios.csv"):
        n, p = x["rule"], x["period"]
        q = items[n]["periods"].setdefault(
            p, dict(nav=[], entries=[], prices={}, variants={}, events={}, clocks={})
        )
        q["variants"][x["scenario"]] = float(x["cagr"])
        if x["scenario"] == "base":
            q.update(
                numbers(
                    x,
                    [
                        "final",
                        "cagr",
                        "drawdown",
                        "worst_day",
                        "intraday_dd",
                        "days",
                        "requested",
                        "submitted",
                        "entry_days",
                        "forced",
                        "max_hold",
                        "max_exposure",
                        "partial_entry",
                        "exit_retry",
                        "net_bp",
                        *STRESS,
                    ],
                )
            )
            for k in ("start", "end", "last_entry", "worst_date"):
                q[k] = x[k]
    for x in read("economics.csv"):
        q = items[x["rule"]]["periods"][x["period"]]
        q.update(
            numbers(
                x,
                [
                    "days_under_floor_flat",
                    "entry_notional",
                    "extra_0_bp",
                    "extra_50_bp",
                    "extra_100_bp",
                    *ECON,
                ],
            )
        )
    for x in read("price_checks.csv"):
        q = items[x["rule"]]["periods"][x["period"]]
        q["prices"][x["reference"] + str(int(float(x["bps"])))] = round(
            float(x["cagr"]), 8
        )
    for x in read("events.csv"):
        n, p = x["rule"], x["period"]
        if n not in items or p not in PERIODS:
            continue
        q = items[n]["periods"][p]
        key = x["side"] + str(int(float(x["hold"])))
        q["events"][key] = numbers(
            x,
            [
                "n",
                "valid",
                "days",
                "crosses_end",
                "notice_blocked",
                "first_bp",
                "price_bp",
                "fund_bp",
                "net_bp",
                "day_bp",
                "win",
                "cap50",
            ],
        )
    for x in read("intervals.csv"):
        if x["metric"] == "event_net_bp" and x["block"] == "90":
            q = items[x["rule"]]["periods"][x["period"]]
            q["event_ci"] = numbers(
                x, ["point", "simultaneous_low", "simultaneous_high"]
            )
    for x in read("order_clocks.csv"):
        q = items[x["rule"]]["periods"][x["period"]]
        q["clocks"][x["version"]] = numbers(x, ["cagr", "under_minimum"])
    for x in read("daily.csv.gz"):
        q = items[x["rule"]]["periods"][x["period"]]
        q["nav"].append(round(float(x["nav"]), 4))
        q["entries"].append(int(float(x["opened"])))
    for n, item in items.items():
        for p in PERIODS:
            a = item["periods"][p]
            assert len(a["nav"]) == a["days"] and len(a["prices"]) == 9
            assert len(a["events"]) == 9 and len(a["clocks"]) == 3
            if "event_ci" in a:
                key = "both" + str(int(item["summary"]["minutes"]))
                assert abs(a["events"][key]["day_bp"] - a["event_ci"]["point"]) < 1e-5
            assert (
                abs(a["nav"][-1] - a["final"]) < 0.0001
                and abs(sum(a[k] for k in ECON[:-1]) - a["net"]) < 0.0001
            )
    # Secondary evidence has different clocks and capital bases. Keep it
    # outside the period controls and never add ticket P&L to the account.
    for n in items:
        items[n]["quotes"] = {}
    for file, fields in [
        (
            "passive.csv",
            ["attempts", "filled_days", "fills", "no_overlap_net", "net_usdt"],
        ),
        ("arrival.csv", ["signals", "fill_days", "fills", "same_size_model", "net"]),
    ]:
        for x in read(file):
            if x["rule"] not in items:
                continue
            mode = (
                x["execution"]
                if "execution" in x
                else ("full" if float(x["depth"]) == 1 else "half")
            )
            sample = items[x["rule"]]["quotes"].setdefault(mode, {})
            sample[x["sample"]] = numbers(
                x,
                [
                    *fields,
                    "days",
                    "mean_day",
                    "simultaneous_lower",
                    "simultaneous_upper",
                ],
            )
    for item in items.values():
        assert len(item["quotes"]) == 4 and all(
            set(e) == {"initial", "additional"} for e in item["quotes"].values()
        )
    headlines = {}
    for x in read("headline_capacity.csv"):
        key = f"{x['sample']}_{x['kind']}_{x['minutes']}_{x['delay']}"
        assert key not in headlines
        headlines[key] = numbers(
            x,
            [
                "events",
                "days",
                "fills",
                "partial",
                "retries",
                "day_usdt",
                "simultaneous_low_usdt",
                "simultaneous_high_usdt",
                "worst_ticket",
            ],
        )
    assert len(headlines) == 54

    text = json.dumps(
        items, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("</", "<\\/")
    overview(folder, items)
    page = (HERE / "viewer.html.in").read_text()
    assert page.count("@@HEADLINES@@") == 1
    page = page.replace(
        "@@HEADLINES@@", json.dumps(headlines, separators=(",", ":"), allow_nan=False)
    )
    assert page.count("@@DATA@@") == 1
    (folder / "report.html").write_text(page.replace("@@DATA@@", text))
    print(
        "viewer", len(items), "rules", (folder / "report.html").stat().st_size, "bytes"
    )


if __name__ == "__main__":
    build()
