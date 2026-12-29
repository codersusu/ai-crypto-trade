"""Assemble the historical experiments without further network requests."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import json
import numpy as np
import pandas as pd
from public_data import D0, D1, HOLD_STOP, ANCHORS, T, SRC, ROOT, sha, tags
import tape
from bars import minute, oi, rates
from recipes import area, all_signals, W


def csv(df, name):
    method = {"method": "gzip", "mtime": 0} if str(name).endswith(".gz") else None
    df.to_csv(name, index=False, float_format="%.12g", compression=method)


@dataclass
class Market:
    symbol: str
    bars: np.ndarray
    marks: np.ndarray
    rates: pd.DataFrame
    interest: np.ndarray
    moments: np.ndarray
    profile: np.ndarray
    seconds: np.ndarray | None
    reconstructed: np.ndarray | None

    @property
    def days(self):
        return len(self.marks) // 1440

    def signals(self, rebuilt=False):
        if rebuilt:
            assert self.reconstructed is not None
            x = np.vstack((self.bars[:W], self.reconstructed))
        else:
            x = self.bars
        return all_signals(self.symbol, x, self.interest, self.moments, self.profile)

    def cut(self, days):
        n = days * 1440
        return Market(
            self.symbol,
            self.bars[: W + n],
            self.marks[:n],
            self.rates.loc[self.rates.sec < n * 60],
            self.interest[: n // 5],
            self.moments[:n],
            self.profile[:days],
            None,
            None,
        )


def compare(x, a):
    common = (x[:, 4] > 0) & (a[:, 4] > 0) & (a[:, 13] == 0)
    if not common.any():
        return {}
    d = x[common] - a[common, :9]
    op = abs(d[:, 0] / x[common, 0]) * 1e4
    cp = abs(d[:, 3] / x[common, 3]) * 1e4
    vol = abs(d[:, 5] / x[common, 5]) * 1e4
    return dict(
        pairs=int(common.sum()),
        official_only=int(((x[:, 4] > 0) & (a[:, 4] == 0)).sum()),
        aggregate_only=int(((a[:, 4] > 0) & ~(x[:, 4] > 0)).sum()),
        **{
            k: int((np.abs(d[:, j]) > tol).sum())
            for j, (k, tol) in enumerate(
                zip(
                    "open high low close volume quote count buy buyquote".split(),
                    [1e-7] * 5 + [1e-4, 0, 1e-7, 1e-4],
                )
            )
        },
        conflicts=int((a[:, 13] > 0).sum()),
        raw_id_gaps=int(a[:, 11].sum()),
        agg_gaps=int(a[:, 12].sum()),
        p99_open_bp=np.quantile(op, 0.99),
        max_open_bp=op.max(),
        open_gt1=(op > 1).sum(),
        max_close_bp=cp.max(),
        close_gt1=(cp > 1).sum(),
        p99_quote_bp=np.quantile(vol, 0.99),
        total_quote_bp=1e4 * (np.nansum(a[:, 5]) / np.nansum(x[:, 5]) - 1),
    )


def artifacts(s, extra, stop):
    parts = tags("fund") + (["2026-12"] if extra else [])
    for tag in parts:
        if date.fromisoformat(tag + "-01") >= stop:
            break
        base = tape.stem(s, tag)
        check = json.loads(base.with_suffix(".json").read_text())
        assert check["parser"] == sha(ROOT / "tapescan.cpp")
        for ext, col in (("npz", "minute"), ("zst", "sec")):
            assert sha(base.with_suffix("." + ext)) == check[col]
        yield tag, base.with_suffix(".npz"), check


def load(s, stop=D1, *, collect_seconds=False, rebuild=True, publish=False):
    extra = stop > D1
    assert D0 < stop <= HOLD_STOP
    days = (stop - D0).days
    n = days * 1440
    x, bars = minute(s, "m1", extra, stop)
    mark, record = minute(s, "mark1", extra, stop)
    y = rates(s, mark, extra)
    o, audit = oi(s, days, extra)
    assert len(x) == W + n and len(mark) == n and len(o) == n // 5
    moments = np.zeros((n, 3))
    profile = np.full((days, 2), np.nan)
    rebuilt = np.full((n, 9), np.nan) if rebuild else None
    sec = np.zeros((n * 60, 5), dtype="i4") if collect_seconds else None
    meta = []
    stats = []
    j = 0
    last = 0
    for tag, path, info in artifacts(s, extra, stop):
        with np.load(path) as arrays:
            z = arrays["minute"][: n - j]
            h = arrays["histogram"][: len(z) // 1440]
        meta.extend(info["raw"])
        gap = info["raw"][0]["a0"] - last - 1 if j else 0
        last = info["raw"][-1]["a1"]
        k = j + len(z)
        v = x[W + j : W + k]
        metrics = compare(v, z)
        if collect_seconds:
            a = tape.load(s, tag)[: len(z) * 60]
            sec[j * 60 : k * 60] = a
            metrics.update(
                seconds=len(a),
                inactive=int((a[:, 0] == 0).sum()),
                under25000=int(((a[:, 0] > 0) & (a[:, 4] < 25000)).sum()),
            )
            del a
        if rebuilt is not None:
            b = z[:, :9].copy()
            b[(z[:, 13] > 0) | (z[:, 4] <= 0)] = np.nan
            published_empty = (v[:, 4] == 0) & (z[:, 4] == 0) & (z[:, 13] == 0)
            b[published_empty] = v[published_empty]
            rebuilt[j:k] = b
        vals = z[:, [4, 5, 10]]
        vals[z[:, 13] > 0] = np.nan
        moments[j:k] = vals
        for day, g in enumerate(z.reshape(-1, 1440, 14)):
            live = g[:, 4] > 0
            if (g[:, 13] > 0).any() or not live.any():
                continue
            profile[j // 1440 + day] = area(h[day], g[live, 2].min(), g[live, 1].max())
        stats.append(
            dict(symbol=s, tag=tag, minutes=len(z), between_agg_gap=gap, **metrics)
        )
        j = k
    assert j == n
    if publish:
        assert stop in [D1, HOLD_STOP] and collect_seconds
        pre = ("dec_" if extra else "") + s[:3].lower() + "_"

        def sample(rows, field):
            return pd.DataFrame(
                [r for r in rows if not extra or r[field].startswith("2026-12")]
            )

        csv(sample(bars + record, "tag"), T / f"{pre}bars.csv")
        csv(sample(stats, "tag"), T / f"{pre}precision.csv")
        csv(sample(meta, "period"), SRC / f"{pre}aggregates.csv")
        csv(sample(audit, "tag"), T / f"{pre}oi.csv.gz")
        subset = y.loc[y.sec >= (D1 - D0).days * 86400] if extra else y
        csv(
            subset[
                [
                    "fundingTime",
                    "rate",
                    "archive_status",
                    "proxy",
                    "px",
                    "minute_mark",
                    "hi",
                    "lo",
                    "late_ms",
                ]
            ],
            T / f"{pre}funding.csv.gz",
        )
    return Market(s, x, mark, y, o, moments, profile, sec, rebuilt)


def prefix_check(m):
    """Compare every ticket and exit clock against a newly recomputed truncated dataset."""
    s = m.symbol
    original = m.signals()
    cuts = {max(22, min(m.days - 1, d)) for d in [59, 490, 1391, 1842, m.days - 4]}
    for d in sorted(cuts):
        current = m.cut(d).signals()
        for rule, a in current.items():
            b = original[rule].prefix(d * 1440)
            np.testing.assert_allclose(
                a.tickets, b.tickets, atol=1e-8, rtol=1e-11, err_msg=rule
            )
            np.testing.assert_array_equal(a.long_close, b.long_close)
            np.testing.assert_array_equal(a.short_close, b.short_close)
        print(s, "prefix", d, len(current), flush=True)
    return {k: len(v.tickets) for k, v in original.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through", default=str(D1), help="exclusive UTC date")
    p.add_argument("--symbol", choices=ANCHORS, default="BTCUSDT")
    args = p.parse_args()
    market = load(args.symbol, date.fromisoformat(args.through), rebuild=False)
    print(prefix_check(market))
