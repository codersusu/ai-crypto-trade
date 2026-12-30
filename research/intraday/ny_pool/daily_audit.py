"""Readable, side-by-side decision log for the two fixed eight-hour accounts."""

import numpy as np
import pandas as pd

from base import OUT, SRC, START_CASH, TRADE_DAYS, opens, read

FILTER = "rule=='U_KEEP_range' and hours==8"


def build():
    x = opens()
    picks = read("decisions").set_index("date")
    dates = TRADE_DAYS.strftime("%Y-%m-%d")
    assert picks.index.equals(dates)
    majors = x[x.symbol.isin(["ETH", "BTC"])].pivot(
        index="date", columns="symbol", values="ret"
    )
    complete = majors.notna().all(axis=1)
    core = picks.B2 >= 0
    assert (core == ((majors.abs().max(axis=1) >= 0.006) & complete)).all()
    raw = picks.U36
    candidate = raw.where(complete & ~core & (raw >= 0))
    ratios = candidate.map(read("risk_day", SRC).set_index("oid").ratio)
    add = candidate.notna() & (ratios < 2)
    selected = picks.B2.where(core, candidate.where(add))
    tag = np.select(
        [core, ~complete, add, candidate.isna(), ratios >= 2],
        [
            "主币",
            "空仓-主币观测不足",
            "主币未触发-补单",
            "空仓-无合格补单",
            "空仓-高低比达到两倍",
        ],
        default="空仓-无高低比",
    )
    left = read("add_ledger").query(FILTER).set_index("date")
    right = read("paired_detail").query(FILTER).set_index("date")
    assert (core.sum(), add.sum()) == (634, 875)
    for table in (left, right):
        assert np.array_equal(table.oid, selected.dropna())
        assert table.index.equals(selected.dropna().index)
        assert np.array_equal(table.symbol, selected.dropna().map(x.symbol))
        np.testing.assert_allclose(
            table.before,
            table.after.shift(1, fill_value=START_CASH),
            rtol=0,
            atol=1.0e-6,
        )
    assert (left.exposure > 0).sum() == 1499
    assert right.qty.gt(0).all() and (right.penalty == 0).all()
    assert np.array_equal(right.ret, selected.dropna().map(x.ret))
    name = selected.map(x.symbol).fillna("")
    alt = candidate.map(x.symbol).fillna("")
    for s in (name, alt):
        assert not s.str.match(r"^[=+@-]").any()
    z = pd.DataFrame(index=dates)
    z["决策日_纽约"] = dates
    z["10时决策_UTC分钟"] = (
        pd.to_datetime(dates)
        .tz_localize("America/New_York")
        .shift(10, freq="h")
        .tz_convert("UTC")
        .strftime("%H:%M")
    )
    assert np.array_equal(
        z["10时决策_UTC分钟"],
        x.groupby("date").t.first().map(lambda i: f"{i // 60:02d}:{i % 60:02d}"),
    )
    z["BTC开盘涨跌_bp"] = majors.BTC * 10000
    z["ETH开盘涨跌_bp"] = majors.ETH * 10000
    z["决策"] = tag
    z["主币空白日候选"] = alt
    z["候选开盘涨跌_bp"] = candidate.map(x.ret) * 10000
    z["候选过去24小时高低比"] = ratios
    z["选中合约身份"] = name
    z["方向"] = np.select(
        [selected.map(x.ret) > 0, selected.map(x.ret) < 0], ["多", "空"], default=""
    )
    z["选中涨跌_bp"] = right.ret * 10000
    z["选中09时29分收盘"] = selected.map(x.start)
    z["选中09时59分收盘"] = selected.map(x.close)
    z["分钟0.1%_入场"] = np.select(
        [selected.isna(), left.exposure.reindex(dates).gt(0)],
        ["无信号", "成交"],
        default="未成交",
    )
    z["分钟0.1%_净损益"] = left.net.reindex(dates, fill_value=0)
    z["分钟0.1%_期末权益"] = left.after.reindex(dates).ffill().fillna(START_CASH)
    z["同向1%_数量"] = right.qty
    z["同向1%_开仓价"] = right.entry
    z["同向1%_平仓均价"] = right.exit
    z["同向1%_额外退出分钟"] = right.end_min - 481
    z["同向1%_毛损益"] = right.gross
    turnover = (right.entry + right.exit) * right.qty
    z["同向1%_佣金支出"] = 0.0005 * turnover
    z["同向1%_其他摩擦支出"] = 0.0003 * turnover
    z["同向1%_净资金费收入"] = right.funding
    z["同向1%_净损益"] = right.net.reindex(dates, fill_value=0)
    z["同向1%_期末权益"] = right.after.reindex(dates).ffill().fillna(START_CASH)
    for prefix in ("分钟0.1%", "同向1%"):
        np.testing.assert_allclose(
            z[prefix + "_净损益"].cumsum() + START_CASH,
            z[prefix + "_期末权益"],
            rtol=0,
            atol=1.0e-6,
        )
    z.to_csv(
        OUT / "daily.csv",
        index=False,
        encoding="utf-8-sig",
        lineterminator="\n",
        float_format="%.12g",
    )
    print("Weekdays", len(z), dict(z["决策"].value_counts()))


if __name__ == "__main__":
    build()
