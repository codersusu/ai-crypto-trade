"""Descriptive decomposition, using the fixed 2025 boundary. No causal labels.

Coinbase volume after a decision and the same day's NASDAQ close are used
ONLY to describe historical co-movement, never as trading inputs.
"""

import numpy as np
import pandas as pd
from common import T, CACHE, csv, MAJORS
from opportunities import within
from performance import decisions

YEARS = [str(y) for y in range(2021, 2027)]


def interval(x, name):
    return x[x.date.str.startswith(name)] if name in YEARS else x[within(x, name)]


def item(x):
    r = x.net_bp
    correct = x.gross > 0
    return dict(
        n=len(x),
        hit=correct.mean(),
        win=(r > 0).mean(),
        mean=r.mean(),
        median=r.median(),
        right=r[correct].mean(),
        wrong=r[~correct].mean(),
        gross=(1e4 * x.gross / x.notional).mean(),
        fund=(1e4 * x.funding / x.notional).mean(),
        opening=x.r.abs().mean(),
        between=(x.r.abs() < 0.009).mean(),
        eth=(x.asset == "ETH").mean(),
        short=(x.side < 0).mean(),
        holiday=(~x.xnys).mean(),
        top5=r.nlargest(5).sum(),
        no_five=r.drop(r.nlargest(5).index).mean() if len(x) > 5 else np.nan,
        no_worst5=r.drop(r.nsmallest(5).index).mean() if len(x) > 5 else np.nan,
    )


def delta(x, y):
    # Symmetric (order-averaged) contribution of the hit rate and two payoffs.
    p = (x["hit"] + y["hit"]) * 0.5
    direction = (
        (y["hit"] - x["hit"])
        * 0.5
        * (y["right"] + x["right"] - y["wrong"] - x["wrong"])
    )
    size_right = p * (y["right"] - x["right"])
    size_wrong = (1 - p) * (y["wrong"] - x["wrong"])
    change = y["mean"] - x["mean"]
    assert abs(change - direction - size_right - size_wrong) < 1e-8
    return dict(
        early=x["mean"],
        late=y["mean"],
        change=change,
        hit_effect=direction,
        win_size=size_right,
        loss_size=size_wrong,
    )


def composition(early, late, keys):
    before = early.groupby(keys).net_bp.agg(["size", "mean"])
    after = late.groupby(keys).net_bp.agg(["size", "mean"])
    if not set(before.index) == set(after.index):
        return None
    old = before["size"] / len(early)
    new = after["size"] / len(late)
    mix = ((new - old) * (before["mean"] + after["mean"]) / 2).sum()
    rates = ((new + old) * (after["mean"] - before["mean"]) / 2).sum()
    assert abs(mix + rates - (late.net_bp.mean() - early.net_bp.mean())) < 1e-8
    return dict(
        group="_".join(keys),
        cells=len(old),
        smallest=min(before["size"].min(), after["size"].min()),
        mix=mix,
        within_group=rates,
        change=mix + rates,
    )


def economy(raw):
    d = decisions()
    t = raw.merge(
        d[["date", "r", "xnys", "accept", "dual", "F"]],
        on="date",
        validate="many_to_one",
    )
    t["size"] = pd.cut(
        t.r.abs(),
        [0, 0.009, 0.015, 2],
        labels=["0.6-0.9", "0.9-1.5", "1.5+"],
        right=False,
    ).astype(str)
    out = []
    attribution = []
    mix = []
    for rule, panel in t.groupby("rule"):
        for segment in ["all", "accepted", "excluded"]:
            if segment != "all":
                if rule not in ("raw_4", "raw_7", "raw_8", "raw_dual"):
                    continue
                a = panel[
                    (panel.date >= "2023-01-01")
                    & (panel.accept == (segment == "accepted"))
                ]
            else:
                a = panel
            before = "early" if segment == "all" else "test_early"
            base = interval(a, before)
            for period in list(dict.fromkeys([before, "late", "test"] + YEARS)):
                b = interval(a, period)
                if not len(b):
                    continue
                for bucket, k in [
                    ("all", b),
                    ("ETH", b[b.asset == "ETH"]),
                    ("BTC", b[b.asset == "BTC"]),
                    ("long", b[b.side == 1]),
                    ("short", b[b.side == -1]),
                    ("xnys", b[b.xnys]),
                    ("holiday", b[~b.xnys]),
                ]:
                    if not len(k):
                        continue
                    out.append(
                        dict(
                            rule=rule,
                            segment=segment,
                            period=period,
                            bucket=bucket,
                            **item(k),
                        )
                    )
            for period in ["late", "2025", "2026"]:
                q = interval(a, period)
                attribution.append(
                    dict(
                        rule=rule,
                        segment=segment,
                        start=before,
                        end=period,
                        **delta(item(base), item(q)),
                    )
                )
                for keys in [
                    ["asset"],
                    ["side"],
                    ["size"],
                    ["xnys"],
                    ["asset", "side"],
                    ["asset", "side", "size"],
                ]:
                    z = composition(base, q, keys)
                    if z:
                        mix.append(
                            dict(
                                rule=rule,
                                segment=segment,
                                start=before,
                                end=period,
                                **z,
                            )
                        )
    csv(out, "regimes.csv")
    csv(attribution, "payoff_changes.csv")
    csv(mix, "mix_changes.csv")
    x = pd.DataFrame(attribution)
    print(
        x[(x.rule == "raw_4") & (x.segment == "all")].round(3).to_string(index=False),
        flush=True,
    )


def correlates():
    # Macro returns in THIS function are end-of-day controls only.
    nd = (
        pd.read_csv(CACHE / "NASDAQ100.csv", index_col=0, na_values=".")
        .NASDAQ100.dropna()
        .pct_change()
    )
    cal = pd.read_csv(T / "calendar.csv.gz")
    cb = pd.read_csv(T / "daily_gaps.csv.gz", float_precision="round_trip")
    output = []
    for s in MAJORS:
        x = cb[(cb.asset == s) & within(cb, "all")].copy()
        b = cal.set_index("date")
        x["opening"] = x.date.map(b[s + "_ret"])
        x["r_nasdaq"] = x.date.map(nd)
        x["us_morning"] = x.cb_open_0 / x.cb_day
        for period in ["early", "test_early", "late"] + YEARS:
            a = interval(x, period)
            both = a[a.xnys].dropna(subset=["opening", "r_nasdaq"])
            output.append(
                dict(
                    asset=s,
                    period=period,
                    weekdays=len(a),
                    observed=a.cb_us_share.count(),
                    open_share=a.us_morning.mean(),
                    nyse_share=a.cb_us_share.mean(),
                    nyse_median=a.cb_us_share.median(),
                    morning_median=a.us_morning.median(),
                    btc_eth_move=a.opening.abs().mean(),
                    rv=a.rv24.mean(),
                    market_days=len(both),
                    same_day_corr=both.opening.corr(both.r_nasdaq),
                    same_day_ranks=both.opening.corr(both.r_nasdaq, method="spearman"),
                )
            )
    csv(output, "market_context.csv")
    print(
        pd.DataFrame(output)
        .query("period in ['early','late']")
        .round(5)
        .to_string(index=False),
        flush=True,
    )


def main():
    raw = pd.read_csv(T / "holdings.csv.gz", float_precision="round_trip")
    economy(raw)
    correlates()


if __name__ == "__main__":
    main()
