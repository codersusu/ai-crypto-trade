"""Document the ambiguity in the hand-off. Diagnostic paths, no search winner.

Do NOT promote any of these to the original model. It is not possible to infer
179 individual predictions from the few published totals. All changes below
operate on finished history only; changing a label does not change the fees of
the test account.
"""

import numpy as np
import pandas as pd
from common import T, csv, MAJORS
from features import M2, F, past, rvseries, macros, prev40, change
from opportunities import calendar, within
from performance import decisions, MODELS
from ridge import load, walk
from baselines import orders
from sim import run, Market, stats


def calendar_variants(m, x, daily):
    c = calendar()
    c = c[c.date >= "2020-03-01"].reset_index(drop=True)
    jobs = []
    for asset in MAJORS:
        a = m.bars[asset]
        z = c.copy()
        wk = z.weekday
        t = c.t.to_numpy()
        close = a["c"]
        # Realized volatility from 5-minute grids with different last closes.
        for shift in range(5):
            grid = t - shift
            v = pd.Series(rvseries(close, grid), index=z.index)
            z[f"rv24_{shift}"] = v
            z.loc[wk, f"rv60_{shift}"] = v[wk] / past(v[wk], 60)
            if shift == 0:
                z["calendar60"] = v / past(v, 60)
                z.loc[wk, "mean60"] = v[wk] / past(v[wk], 60, "mean")
                z.loc[wk, "including60"] = v[wk] / past(v[wk], 60, offset=0)
        pre = pd.Series(rvseries(close, t - 30), index=z.index)
        z["pre_rv"] = pre
        z.loc[wk, "pre_60"] = pre[wk] / past(pre[wk], 60)
        ix = t[:, None] - np.arange(30, 0, -1)
        for key in ["q", "v"]:
            y = pd.Series(a[key][ix].sum(1))
            z.loc[wk, key + "_work"] = y[wk] / past(y[wk], 20)
            z.loc[wk, key + "_incl"] = y[wk] / past(y[wk], 20, offset=0)
            z[key + "_days"] = y / past(y, 20)
        ix = t[:, None] - np.arange(1440, 0, -5)
        v = pd.Series(np.linalg.norm(np.diff(np.log(close[ix]), axis=1), axis=1))
        z["first"] = v
        z.loc[wk, "first60"] = v[wk] / past(v[wk], 60)
        z["asset"] = asset
        jobs.append(z)
    full = pd.concat(jobs, ignore_index=True)
    alt = x[["asset", "date"]].merge(full, validate="one_to_one")
    np.testing.assert_allclose(alt.rv24_0, x.rv24, rtol=1e-10)
    np.testing.assert_allclose(alt.rv60_0, x.rv60, rtol=1e-10)
    np.testing.assert_allclose(alt.q_work, x.turnover20, rtol=1e-10)
    yield "calendar_rv60", dict(rv60=alt.calendar60)
    yield "mean_rv60", dict(rv60=alt.mean60)
    yield "include_today_rv60", dict(rv60=alt.including60)
    yield "rv_pre930", dict(rv24=alt.pre_rv, rv60=alt.pre_60)
    yield "first_287", dict(rv24=alt["first"], rv60=alt.first60)
    for lag in range(1, 5):
        yield (
            "rv_earlier_" + str(lag),
            dict(rv24=alt[f"rv24_{lag}"], rv60=alt[f"rv60_{lag}"]),
        )
    for col in ["q_days", "q_incl", "v_work", "v_days"]:
        yield "turnover_" + col, dict(turnover20=alt[col])
    for name in ["BTC", "ETH", "mean", "pooled"]:
        if name == "pooled":
            total = daily.groupby("date")[["cb_us", "cb_day"]].sum(min_count=2)
            v = change(total.cb_us / total.cb_day)
            yield "pooled_share", dict(us_change=x.date.map(v))
        else:
            group = (
                daily[daily.asset == name].set_index("date")
                if name != "mean"
                else daily.groupby("date").mean(numeric_only=True)
            )
            for col in ["us_change", "us_overlap", "us_utc", "utc_overlap"]:
                yield name + "_" + col, dict(us_change=x.date.map(group[col]))
    # Drop incomplete observations before counting historical business days.
    for feature, col in [("valid_days", "cb_us_share"), ("valid_utc", "cb_utc_share")]:
        z = daily[["date", "asset", col]].copy()
        # For a day with unavailable current volume do NOT condition on that
        # information. Query the past observations strictly before the date.
        vals = []
        for r in x.itertuples():
            q = z[(z.asset == r.asset) & (z.date < r.date)][col].dropna()
            vals.append(q.iloc[-20:].mean() - q.iloc[-120:-20].mean())
        yield feature, dict(us_change=vals)


def variants(m, x, y):
    yield "original", "registered", x, y, {}
    daily = pd.read_csv(T / "daily_gaps.csv.gz", float_precision="round_trip")
    for term, replacement in calendar_variants(m, x, daily):
        yield term, "clock", x.assign(**replacement), y, {}
    for var, opts in {
        "us_change": ["us_overlap", "us_utc", "utc_overlap", "us_strict"],
        "cb20": ["cb_mult_15", "cb_mult_30"],
        "prev40": ["prev40partial", "prev40clip", "prev40gross"],
        "oi_change": ["at_oi_lag30"],
        "perp_aggr": ["base_aggr"],
        "dir24": ["pre24"],
        "dir7": ["pre7"],
        "rv60": ["rv30", "rv30work"],
    }.items():
        for alt in opts:
            yield alt, "column", x.assign(**{var: x[alt]}), y, {}
    for name in M2:
        yield "exclude_" + name, "ablation", x.assign(**{name: np.nan}), y, {}
    yield "before_open", "clock", x.assign(dir24=x.pre24, dir7=x.pre7), y, {}
    yield (
        "log_returns",
        "returns",
        x.assign(
            dir24=np.log1p(x.dir24 * x.side) * x.side,
            dir7=np.log1p(x.dir7 * x.side) * x.side,
        ),
        y,
        {},
    )
    yield (
        "prior_vix",
        "macro",
        x.assign(vix=macros(x.date.to_numpy(), "VIXCLS", 1)[0]),
        y,
        {},
    )
    yield (
        "prior_nasdaq",
        "macro",
        x.assign(nasdaq=macros(x.date.to_numpy(), "NASDAQ100", 1)[0] * x.side),
        y,
        {},
    )
    yield "third_close", "macro", x.assign(nasdaq=x.nasdaq_lag3, vix=x.vix_lag3), y, {}
    yield "without_macro", "availability", x.assign(nasdaq=np.nan, vix=np.nan), y, {}
    yield (
        "strict_clocks",
        "availability",
        x.assign(cb20=x.cb_mult_15, oi_change=x.at_oi_lag30),
        y,
        {},
    )
    yield (
        "no_live_feeds",
        "availability",
        x.assign(cb20=np.nan, oi_change=np.nan),
        y,
        {},
    )
    yield (
        "binance_only",
        "availability",
        x.assign(cb20=np.nan, vix=np.nan, nasdaq=np.nan, us_change=np.nan),
        y,
        {},
    )
    yield (
        "bars_rates",
        "availability",
        x.assign(
            cb20=np.nan, vix=np.nan, nasdaq=np.nan, us_change=np.nan, oi_change=np.nan
        ),
        y,
        {},
    )
    for change_values in [True, False]:
        for label, target in {
            "balance_bp": y.net_bp_4 * y.notional_4 / 1000,
            "gross": y.gross_4 / y.notional_4 * 10000,
            "taker_only": y.net_bp_4 + 6,
            "no_funding": y.net_bp_4 - 10000 * y.funding_4 / y.notional_4,
        }.items():
            data = x.assign(prev40=prev40(target)) if change_values else x
            yield (
                label + ("_both" if change_values else "_target"),
                "label",
                data,
                y.assign(net_bp_4=target),
                {},
            )
    for k, arg in {
        "after_fill": {"sd_after": True},
        "clip_accounts": {"clip_y": 500 / 0.60},
        "no_clip_y": {"clip_y": 1e6},
        "no_clip_x": {"clip_z": 1e6},
        "window729": {"days": 729},
        "window731": {"days": 731},
        "half_penalty": {"alpha": 25},
        "double_penalty": {"alpha": 100},
        "half_window": {"days": 365},
        "longer_window": {"days": 1095},
    }.items():
        yield k, "fit", x, y, arg


def f_variants(x, y):
    yield "original", "registered", x, y, {}
    for name, mapping in {
        "base_units": {"perp_int": "perp_base", "spot_int": "spot_base"},
        "include_recent": {
            "perp_int": "perp_inclusive",
            "spot_int": "spot_inclusive",
            "cb_int": "cb_inclusive",
        },
        "lag_interest": {"oi": "oi_lag30"},
        "lag_iv": {"dvol": "dvol_lag"},
        "without_iv": {"dvol": None},
        "without_oi": {"oi": None},
        "no_coinbase": {"cb_ret": None, "cb_int": None},
        "no_aux": {"aux_mean": None, "aux_share": None},
        "without_cross_exchange": {"dvol": None, "cb_ret": None, "cb_int": None},
    }.items():
        alt = {
            prefix + k: (x[prefix + v] if v else np.nan)
            for prefix in ("at_", "four_")
            for k, v in mapping.items()
        }
        yield name, "inputs", x.assign(**alt), y, {}
    for name, mapping in {
        "hold5": {"rv_hold": "rv_hold_5"},
        "close_only": {
            k: "close_" + k for k in ("amplitude", "adverse", "giveback", "favorable")
        },
        "rv30mean": {"rv30": "rv30mean"},
        "rv30work": {"rv30": "rv30work"},
        "pre7": {"dir7": "pre7"},
        "pre_eff": {"eff24": "pre_eff24"},
        "hold_total": {"spot_hold": "spot_sum", "perp_hold": "perp_sum"},
    }.items():
        yield name, "column", x.assign(**{k: x[v] for k, v in mapping.items()}), y, {}
    yield "no_indicators", "fit", x, y, dict(indicators=False)
    yield "no_clip_y", "fit", x, y, dict(clip_y=1e6)
    yield "no_clip_x", "fit", x, y, dict(clip_z=1e6)
    yield (
        "balance_target",
        "label",
        x,
        y.assign(inc_bp=y.inc_bp * y.notional_4 / 1000),
        {},
    )


def evaluate(method, gen, m, data):
    results = []
    series = []
    base = data[data.date >= "2023-01-01"].copy()
    for no, (name, family, x, y, options) in enumerate(gen):
        pred = walk(x, y, method, **options)[0]
        d = base.copy()
        scores = pred[x.date >= "2023-01-01"]
        assert len(d) == len(scores)
        if name == "original":
            np.testing.assert_allclose(scores, d[method + "_bp"], atol=1e-8)
        tag = dict(model=method, variant=name, family=family)
        prior = d.accept if method == "M2" else d.F
        d["swap"] = (scores > 0) != prior
        d["accept" if method == "M2" else "F"] = scores > 0
        d["missing"] = ~np.isfinite(scores)
        series.append(
            pd.DataFrame(
                dict(
                    **tag,
                    date=d.date,
                    asset=d.asset,
                    prediction=scores,
                    accept=d.accept,
                    extend=d.F,
                    changed=d.swap,
                )
            )
        )
        for span in ["test", "test_early", "late"]:
            u = d[within(d, span)]
            for rule in MODELS if method == "M2" else ["M2_F"]:
                plans = orders(u, rule)
                trades, _ = run(m, plans, risk=True)
                info = stats(trades, span)
                results.append(
                    dict(
                        **tag,
                        period=span,
                        rule=rule,
                        opportunities=len(u),
                        missing=u.missing.sum(),
                        switched=int(u.swap.sum()),
                        used_changes=int(
                            (u.swap if method == "M2" else (u.swap & u.accept)).sum()
                        ),
                        **info,
                    )
                )
        if no % 10 == 0:
            print(method, no, name, flush=True)
    return results, series


def main():
    m = Market("gaps", want_spot=False)
    x, y = load()
    d = decisions()
    assert x.date.tolist() == d.date.tolist()
    assert x[M2 + F].shape[1] == 65
    a, b = evaluate("M2", variants(m, x, y), m, d)
    f, g = evaluate("F", f_variants(x, y), m, d)
    csv(a + f, "specifications.csv.gz")
    csv(pd.concat(b + g, ignore_index=True), "spec_scores.csv.gz")


if __name__ == "__main__":
    main()
