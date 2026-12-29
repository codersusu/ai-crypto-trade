"""Build the short source-to-ledger index displayed by the offline reader."""

from __future__ import annotations

import csv
from datetime import date

from channels import DATES
from recipes import SOURCE_DATES
from public_data import T, SRC, D0, D1
from runpy import run_path

# The frozen parent directory also contains report.py. Select the local reader.
reader = run_path(str(T.parent / "report.py"))
RULES, read = reader["RULES"], reader["read"]


# A link points to the specific version we read. A second link, when useful,
# points to the author, associated video or code rather than another test.
DESCRIPTIONS = {
    "OPEN_PUSH": ("X", "5 分钟。放量突破日初区间，并与日开方向及持仓量变化确认。"),
    "OPEN_RETEST": ("X", "5 分钟。开盘后一小时内回踩 UTC 日开，收盘确认后入场。"),
    "RECLAIM": ("X", "1 分钟。卖量激增并刺破此前一小时支撑，下一根阳线收回。仅多。"),
    "VALUE": (
        "X",
        "30 分钟。昨日实体较小，低开后连续两次收回价值区。只取得原帖开头，规则另行设计。",
    ),
    "SPIKE": (
        "X",
        "15 分钟。新低同时放量，下一根止跌并收回区间。把山寨币示例应用到两个主流合约。",
    ),
    "VW_TREND": (
        "X",
        "15 分钟。交易价突破当日 VWAP 带，同时要求斜率较陡、波动带较宽。",
    ),
    "VW_FADE": ("X", "15 分钟。日内 VWAP 斜率较小、波动带较窄，等价格从带外收回。"),
    "EMA3": (
        "Reddit",
        "3 小时。均线方向确认后，上穿 EMA34 做多。这里限制持有四小时，另测跨夜版。",
    ),
    "HA1": ("Reddit", "1 分钟。RSI 下穿 32 后等平均 K 线转阳。按真实合约价格成交。"),
    "HA5": ("Reddit", "5 分钟。与 1 分钟版采用相同 RSI 与平均 K 线条件。"),
    "NY_ORB": (
        "Reddit",
        "15 分钟。美股交易日，突破纽约 09:30 至 09:45 区间高点做多。采用留存代码日期。",
    ),
    "MACD15": (
        "YouTube",
        "15 分钟。价格在 EMA200 上方，MACD 在零轴下方金叉。周期为本研究补全。",
    ),
    "MACD30": (
        "YouTube",
        "30 分钟。对 MACD 加入前一 UTC 日收盘高于日 EMA9 的趋势限制，仅多。源自黄金示例。",
    ),
    "ST30": (
        "YouTube",
        "30 分钟。Supertrend 翻转与 EMA200 确认，按翻转时的指标线设风险距离。",
    ),
    "STM15": ("YouTube", "15 分钟。Supertrend、EMA200 确认方向，MACD 交叉触发。"),
    "RAY_BB": (
        "YouTube",
        "15 分钟。下探支撑并收在布林下轨外，等看涨吞没。以作者配文为准。",
    ),
    "RSI2": (
        "GitHub",
        "15 分钟。长均线判断趋势，短期 RSI 极值入场，回到五期均线退出。",
    ),
    "SCALP": ("GitHub", "1 分钟。低于低价均线，ADX 和快速随机指标同时满足。仅多。"),
    "BB60": (
        "GitHub",
        "1 小时。跌到布林下轨外并满足 RSI 条件后做多，信号来自股票示例。",
    ),
    "SQUEEZE": (
        "TradingView",
        "15 分钟。布林带从肯特纳通道内向两端释放，按动量符号入场。",
    ),
    "UT15": (
        "QuantNomad",
        "15 分钟。真实收盘穿过 ATR 跟踪线，反向穿越平仓，不同时反手。",
    ),
    "JOEL": ("TradingView", "5 分钟。均线交叉后的 MACD 柱极值，按脚本历史分支。"),
    "JOEL_LIVE": (
        "TradingView",
        "5 分钟。模拟脚本实时分支，MACD 输入延一根，均线不延。",
    ),
    "ICHIMOKU": (
        "GitHub",
        "1 小时。一目均衡表的趋势及迟行条件首次同时成立。只用已知数据。",
    ),
    "TRIPLE": (
        "TradingView",
        "15 分钟。三条 Supertrend 多数表决，与随机 RSI 及 EMA200 确认。",
    ),
    "PIVOT_VW": (
        "TradingView",
        "15 分钟。昨日枢轴位、当日 VWAP、随机 RSI 及两根同向线确认。反向信号或收盘盈利超过 1% 退出。",
    ),
    "CORAL": (
        "TradingView",
        "1 小时。Coral 趋势中回调后重新越线，附加方向与强度过滤。",
    ),
    "PRO_STOCH": (
        "TradingView",
        "15 分钟。EMA 顺序和回调确认，随机 RSI 在已确认局部极值之间改善。",
    ),
    "EMP_HA": (
        "TradingView",
        "1 小时。均线金叉后平均 K 线转阳并延续，另加回撤约束。仅多。",
    ),
}


def link(rule, rows):
    platform, idea = DESCRIPTIONS[rule]
    refs = [r for r in rows if rule in r["rules"].split()]
    source = next(r for r in refs if r["platform"] == platform)
    if rule.startswith("VW_"):
        target = "2102759722160120133" if rule == "VW_TREND" else "2102759737972732176"
        source = next(r for r in refs if r["link"].endswith(target))
    primary, other = source["link"], ""
    if platform == "YouTube":
        primary, other = source["inspected_via"], source["link"]
    elif platform == "TradingView" or rule == "NY_ORB":
        other = next((r["link"] for r in refs if r["platform"] == "GitHub"), "")
    elif platform == "GitHub":
        other = next((r["link"] for r in refs if r["platform"] == "YouTube"), "")
    assert primary.startswith("https://") and (
        not other or other.startswith("https://")
    )
    return dict(platform=platform, idea=idea, link=primary, related=other)


def index():
    with (SRC / "references.csv").open(encoding="utf-8", newline="") as f:
        refs = list(csv.DictReader(f))
    dates = SOURCE_DATES | DATES
    assert dates.keys() == DESCRIPTIONS.keys() == RULES.keys()
    for c in ("btc", "eth"):
        perf = {
            (x["rule"], x["period"], x["scenario"]): x
            for tail in ("_", "_extra_")
            for x in read(c + tail + "performance")
        }
        for name, title in RULES.items():
            raw = perf[name, "late", "gross"]
            normal = perf[name, "late", "standard"]
            earlier = perf[name, "whole", "standard"]
            ref = perf.get((name, "published", "standard"), {})
            published = max(D0, date.fromisoformat(dates[name]) + date.resolution)
            if ref:
                assert ref["start"] == str(published) and ref["stop"] == str(D1)
            else:
                assert published >= D1
            r = dict(
                asset=c.upper(),
                rule=name,
                title=title,
                **link(name, refs),
                asof=dates[name],
                pub_start=ref.get("start", ""),
                pub_days=ref.get("days", ""),
                pub_trades=ref.get("trades", ""),
                pub_total=ref.get("total", ""),
                whole_total=earlier["total"],
                whole_cagr=earlier["cagr"],
                late_trades=normal["trades"],
                late_no_friction=raw["total"],
                late_total=normal["total"],
                late_stress=normal["stress"],
                late_turnover=normal["turnover"],
                late_cagr=normal["cagr"],
                late_ex5=normal["outside_top5"],
                late_fee=normal["fee"],
                late_execution=normal["execution"],
                late_net_funding=float(normal["received"]) - float(normal["paid"]),
            )
            yield r


if __name__ == "__main__":
    entries = list(index())
    assert len(entries) == 58 and len([r for r in entries if r["pub_start"]]) == 54
    with (T / "strategy_index.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=entries[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(entries)
