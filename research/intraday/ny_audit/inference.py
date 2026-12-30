"""Synchronized calendar-day block resampling of already known results.

The same blocks of dates drive every realized portfolio and paired comparison.
This is inference conditional on the fitted rules. It does not reproduce the
unknown number of other strategies tried before the hand-off.
"""

import argparse
import numpy as np
import pandas as pd
from common import T, csv
from performance import CORE, MODELS, decisions
from opportunities import WINDOWS, within
from sim import Market, run
from baselines import orders

FIXED = [f"raw_{i}" for i in range(1, 9)]
ALL = FIXED + ["raw_dual"] + MODELS
PAIRS = [(r, "raw_" + r.split("_")[-1]) for r in MODELS if r != "M2_F"] + [
    ("M2_F", "raw_8"),
    ("raw_dual", "raw_8"),
    ("raw_dual", "raw_7"),
    ("M2_dual", "M2_8"),
    ("M2_dual", "M2_7"),
    ("M2_dual", "M2_4"),
    ("M2_F", "M2_8"),
    ("M2_F", "M2_7"),
    ("M2_F", "M2_dual"),
    ("M2_8", "M2_7"),
    ("M2_8", "M2_4"),
]
SAMPLES = 20000
SEED = 1230941
LENGTHS = (30, 90)


def read(name):
    return pd.read_csv(T / name, float_precision="round_trip")


def series():
    # Keep a synchronized log return for all 14 strategies, including no-trade
    # calendar days. Simulate the non-headline holding times independently.
    m = Market("gaps", want_mark=False, want_spot=False)
    d = decisions()
    perf = read("performance.csv")
    perf = perf[(perf["case"] == "base") & (perf.data == "gaps")]
    frames = {}
    trades = []
    for span in ["all", "early", "test", "test_early", "late"]:
        a, b = WINDOWS[span]
        panel = pd.DataFrame(
            index=pd.date_range(a, b, inclusive="left").strftime("%Y-%m-%d")
        )
        for rule in ALL:
            if rule in MODELS and span in ("early", "all"):
                continue
            u = d[within(d, span)]
            t, _ = run(m, orders(u, rule))
            assert t.date.is_unique and t.status.eq("filled").all()
            panel[rule] = (
                np.log(t.after / t.before)
                .set_axis(t.date)
                .reindex(panel.index, fill_value=0)
            )
            total = 1000 * np.expm1(panel[rule].sum())
            if rule in CORE:
                stored = perf[(perf.period == span) & (perf.rule == rule)].net.iloc[0]
                assert abs(total - stored) < 1e-6
            if span == "all":
                trades.append(
                    t[
                        [
                            "date",
                            "side",
                            "asset",
                            "gross",
                            "net",
                            "net_bp",
                            "notional",
                            "entry_px",
                            "exit_px",
                            "funding",
                            "friction",
                            "commission",
                        ]
                    ].assign(rule=rule)
                )
        frames[span] = panel
    return frames, pd.concat(trades, ignore_index=True)


def blocks(n, length, rng, rep):
    # Circular moving blocks with a shortened final block. The distribution
    # treats the historical path as a finite population of possible sequences.
    starts = rng.integers(n, size=(rep, (n + length - 1) // length))
    return ((starts[:, :, None] + np.arange(length)) % n).reshape(rep, -1)[:, :n]


def sampled_sums(x, length, rng, n):
    size = x.shape[0]
    whole, last = divmod(size, length)
    cumulative = np.vstack(
        (np.zeros((1, x.shape[1])), np.cumsum(np.vstack([x, x[:length]]), axis=0))
    )
    running = cumulative[length : length + size] - cumulative[:size]
    idx = rng.integers(size, size=(n, whole))
    total = running[idx].sum(1)
    if last:
        k = rng.integers(size, size=n)
        total += cumulative[k + last] - cumulative[k]
    return total


def tail(a, b):
    return (np.sum(a >= b) + 1) / (len(a) + 1)


def simultaneous(observed, samples):
    sd = samples.std(0, ddof=1)
    assert (sd > 0).all()
    null = (samples - observed) / sd
    limit = np.max(np.abs(null), axis=1)
    critical = np.quantile(limit, 0.95)
    out = []
    for j, value in enumerate(observed):
        z = value / sd[j]
        lo, hi = np.quantile(samples[:, j], [0.025, 0.975])
        out.append(
            dict(
                n=len(samples),
                value=value,
                low=lo,
                high=hi,
                sigma=sd[j],
                sim_low=value - critical * sd[j],
                sim_high=value + critical * sd[j],
                p2=tail(abs(null[:, j]), abs(z)),
                p_adjusted=tail(limit, abs(z)),
                fraction_nonpositive=np.mean(samples[:, j] <= 0),
            )
        )
    return out


def portfolios(data, n):
    results = []
    for p, (span, frame) in enumerate(data.items()):
        x = frame.values
        names = frame.columns.tolist()
        pairs = [(a, b) for a, b in PAIRS if a in names and b in names]
        keys = [(k, "cash") for k in names] + pairs
        design = np.zeros((len(names), len(keys)))
        for j, (a, b) in enumerate(keys):
            design[names.index(a), j] = 1
            if b != "cash":
                design[names.index(b), j] = -1
        obs = x.mean(0) @ design * 365
        for length in LENGTHS:
            rng = np.random.default_rng(SEED + length + p * 100)
            rep = sampled_sums(x, length, rng, n) @ design * 365 / len(x)
            # Cash comparisons and pairwise contrasts share a single family.
            for j, stats in enumerate(simultaneous(obs, rep)):
                a, b = keys[j]
                results.append(
                    dict(
                        period=span,
                        block=length,
                        rule=a,
                        control=b,
                        days=len(frame),
                        family=len(keys),
                        **stats,
                        annual=np.expm1(obs[j]),
                        annual_low=np.expm1(stats["low"]),
                        annual_high=np.expm1(stats["high"]),
                        annual_sim_low=np.expm1(stats["sim_low"]),
                        annual_sim_high=np.expm1(stats["sim_high"]),
                        freq50=(rep[:, j] >= np.log(1.50)).mean()
                        if b == "cash"
                        else np.nan,
                        freq100=(rep[:, j] >= np.log(2)).mean()
                        if b == "cash"
                        else np.nan,
                    )
                )
    return pd.DataFrame(results)


def scan_matrix(values, count, sd):
    """Absolute standardized mean-shift statistic, every eligible month."""
    end = values[:, -1:, :]
    total = count[:, -1:, None]
    left = count[:, :-1, None]
    right = total - left
    ok = (left >= 100) & (right >= 100)
    scale = np.sqrt(np.maximum(0, left * right / total))
    a = values[:, :-1, :] / np.maximum(1, left)
    b = (end - values[:, :-1, :]) / np.maximum(1, right)
    return np.where(ok, (b - a) * scale / sd, 0)


def splits(raw, n):
    idx = pd.date_range(*WINDOWS["all"], inclusive="left").strftime("%Y-%m-%d")
    t = raw[raw.rule.isin(FIXED)]
    v = t.pivot(index="date", columns="rule", values="net_bp").reindex(idx)[FIXED]
    win = (
        t.assign(up=(t.gross > 0).astype(float))
        .pivot(index="date", columns="rule", values="up")
        .reindex(idx)[FIXED]
    )
    matrix = np.column_stack([v, win])
    flag = np.isfinite(matrix[:, 0])
    assert np.all(np.isfinite(matrix) == flag[:, None])
    sd = matrix[flag].std(axis=0, ddof=1)
    filled = np.nan_to_num(matrix)
    grid = (
        np.array(
            [i for i, d in enumerate(idx) if d.endswith("-01") and i > 0] + [len(idx)]
        )
        - 1
    )
    dates = np.r_[idx[grid[:-1] + 1].to_numpy(), ["end"]]
    data = np.cumsum(filled, axis=0)[grid]
    count = np.cumsum(flag)[grid]
    test = scan_matrix(data[None], count[None], sd)[0]
    anchor = np.flatnonzero(dates == "2025-01-01").item()
    assert count[anchor] == 415 and count[-1] - count[anchor] == 219
    names = [(k, c) for k in ["net_bp", "direction"] for c in FIXED]
    details = []
    for j, (kind, rule) in enumerate(names):
        for i, k in enumerate(count[:-1]):
            if min(k, count[-1] - k) < 100:
                continue
            details.append(
                dict(
                    metric=kind,
                    rule=rule,
                    cut=dates[i],
                    before=k,
                    after=count[-1] - k,
                    early=data[i, j] / k,
                    late=(data[-1, j] - data[i, j]) / (count[-1] - k),
                    score=test[i, j],
                )
            )
    final = []
    for length in LENGTHS:
        rng = np.random.default_rng(SEED + length * 449)
        top = []
        fixed = []
        for i in range(0, n, 128):
            ids = blocks(len(idx), length, rng, min(n - i, 128))
            vals = np.cumsum(filled[ids], axis=1)[:, grid]
            obs = np.cumsum(flag[ids], axis=1)[:, grid]
            tmp = scan_matrix(vals, obs, sd)
            top.append(abs(tmp).max(1))
            fixed.append(tmp[:, anchor, :])
        joined = np.vstack(top)
        locked = np.vstack(fixed)
        boot = []
        for lo, hi in [(0, anchor), (anchor, len(grid) - 1)]:
            begin = 0 if lo == 0 else grid[lo] + 1
            end = grid[hi] + 1
            piece = np.column_stack([filled[begin:end], flag[begin:end]])
            sums = sampled_sums(piece, length, rng, n)
            boot.append(sums[:, :-1] / sums[:, -1:])
        ci = np.quantile(boot[1] - boot[0], [0.025, 0.975], axis=0)
        for j, (metric, rule) in enumerate(names):
            value = test[anchor, j]
            j0 = (j // 8) * 8
            pick = np.argmax(abs(test[:, j]))
            mx = abs(test[pick, j])
            final.append(
                dict(
                    metric=metric,
                    rule=rule,
                    block=length,
                    rep=n,
                    cut="2025-01-01",
                    early=data[anchor, j] / count[anchor],
                    late=(data[-1, j] - data[anchor, j]) / (count[-1] - count[anchor]),
                    change_low=ci[0, j],
                    change_high=ci[1, j],
                    anchor=value,
                    peak=mx,
                    peak_split=dates[pick],
                    p_prespecified=tail(abs(locked[:, j]), abs(value)),
                    p_eight_holds=tail(abs(locked[:, j0 : j0 + 8]).max(1), abs(value)),
                    p_holds_and_cut=tail(joined[:, j0 : j0 + 8].max(1), abs(value)),
                    p_both_metrics=tail(joined.max(1), abs(value)),
                    p_peak_cut=tail(joined[:, j], mx),
                    p_peak_family=tail(joined.max(1), mx),
                )
            )
        print("scan", length, flush=True)
    return pd.DataFrame(details), pd.DataFrame(final)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    count = 300 if args.dry else SAMPLES
    frames, raw = series()
    stats = portfolios(frames, count)
    print(
        stats.query(
            "period=='test' and block==30 and rule in ['M2_8','M2_F','M2_dual']"
        )[
            [
                "rule",
                "control",
                "annual",
                "annual_low",
                "annual_high",
                "p2",
                "p_adjusted",
            ]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    whole, sub = splits(raw, count)
    print(
        sub.query("rule=='raw_4'")[
            [
                "metric",
                "block",
                "early",
                "late",
                "change_low",
                "change_high",
                "peak_split",
                "p_prespecified",
                "p_eight_holds",
                "p_holds_and_cut",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
    if args.dry:
        return
    csv(stats, "block_returns.csv")
    csv(whole, "change_scan.csv.gz")
    csv(sub, "change_tests.csv")
    csv(raw, "holdings.csv.gz")
    for name, p in frames.items():
        p.index.name = "date"
    csv(
        pd.concat(
            [p.reset_index().assign(period=k) for k, p in frames.items()],
            ignore_index=True,
        ),
        "daily_returns.csv.gz",
    )


if __name__ == "__main__":
    main()
