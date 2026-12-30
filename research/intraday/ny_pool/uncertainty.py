"""Paired calendar block inference. Entire realized portfolio days are resampled."""

import numpy as np
import pandas as pd

from account import Book
from base import HOURS, OUT, PERIODS, save
from choose import RULES

NBOOT = 10000
BLOCK = (30, 90)


def draw(x, width, n=NBOOT, seed=143021):
    """Circular fixed blocks and one residual block. All columns use the same starts."""
    z = np.asarray(x, float)
    if z.ndim == 1:
        z = z[:, None]
    days, k = z.shape
    assert width < days and np.isfinite(z).all()
    rng = np.random.default_rng(seed + width * 10000 + days)
    prefix = np.cumsum(np.vstack([np.zeros((1, k)), z, z[:width]]), axis=0)
    full = prefix[width : width + days] - prefix[:days]
    count, rem = divmod(days, width)
    tail = prefix[rem : rem + days] - prefix[:days]
    ans = np.empty((n, k))
    for j in range(0, n, 128):
        m = min(128, n - j)
        starts = rng.integers(days, size=(m, count + 1))
        ans[j : j + m] = (full[starts[:, :-1]].sum(1) + tail[starts[:, -1]]) / days
    return ans


def bands(x, boot, level=0.95):
    mu = x.mean(0)
    sd = boot.std(0, ddof=1)
    valid = sd > 1.0e-14
    dev = (boot[:, valid] - mu[valid]) / sd[valid]
    peak = np.max(np.abs(dev), axis=1)
    q = np.quantile(peak, level)
    row = np.abs(np.divide(mu, sd, out=np.zeros_like(mu), where=valid))
    p = (1 + (peak[:, None] >= row).sum(0)) / (len(boot) + 1)
    left, right = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
    return dict(
        mean=mu,
        lo=left,
        hi=right,
        sim_lo=mu - q * sd,
        sim_hi=mu + q * sd,
        sd=sd,
        critical=q,
        p_max=p,
        n_tests=int(valid.sum()),
        boot_gt0=(boot > 0).mean(axis=0),
    )


def inference(b):
    reports = []
    for period, (lo, hi) in PERIODS.items():
        labels = []
        values = []
        for h in HOURS:
            ref = b.select("B2", period)
            v = b.daily(ref, b.path(ref, h), period)
            for k in RULES:
                ids = b.select(k, period)
                x = b.daily(ids, b.path(ids, h), period)
                labels.append((period, k, h, "standalone"))
                values.append(x)
                if k != "B2":
                    labels.append((period, k, h, "relative"))
                    values.append(x - v)
        raw = np.array(values).T
        for width in BLOCK:
            stats = bands(raw, draw(raw, width))
            rows = pd.DataFrame(labels, columns=["period", "rule", "hours", "kind"])
            rows["block"] = width
            rows["draws"] = NBOOT
            for key, vals in stats.items():
                rows[key] = vals
                if key in ["mean", "lo", "hi", "sim_lo", "sim_hi"]:
                    rows["annual_" + key] = np.expm1(vals * 365)
            reports.append(rows)
        print("bootstrapped", period, len(raw), raw.shape[1], flush=True)
    save(pd.concat(reports, ignore_index=True), OUT / "intervals.csv")


if __name__ == "__main__":
    inference(Book())
