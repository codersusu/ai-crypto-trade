"""Measure quote/trade execution proxies at predetermined timestamps; no order placement."""

from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd

from archive import CACHE, TABLE
from external import raw, book_sample, tardis_url, manifest

US = 1_000_000


def snapshots(path, when, lag=0.5):
    """
    Limit price uses only the last *received* book. Arrival, expiry and
    markout are execution diagnostics in exchange time, never predictors.
    """
    fields = ["bid_price", "bid_amount", "ask_price", "ask_amount"]
    out = np.zeros((4, len(when), 5))
    n = 0
    lateness = []
    for a in pd.read_csv(
        path,
        compression="gzip",
        usecols=fields + ["timestamp", "local_timestamp"],
        chunksize=250000,
    ):
        n += len(a)
        lateness.extend((a.local_timestamp - a.timestamp).iloc[::100].tolist())
        for j, s in enumerate([0, lag, lag + 60, lag + 300]):
            k = "timestamp" if j else "local_timestamp"
            z = a[k].values
            b = a if np.all(z[1:] >= z[:-1]) else a.sort_values(k, kind="stable")
            idx = b[k].values.searchsorted(when + int(s * US), side="right") - 1
            keep = idx >= 0
            x = b.iloc[idx[keep]][[k] + fields].to_numpy(dtype=float)
            ok = x[:, 0] >= out[j, keep, 0]
            out[j, np.flatnonzero(keep)[ok]] = x[ok]
    fresh = (
        when[None, :]
        + np.array([0, lag, lag + 60, lag + 300])[:, None] * US
        - out[:, :, 0]
    ) <= 5 * US
    valid = (
        fresh
        & (out[:, :, 1] > 0)
        & (out[:, :, 3] > out[:, :, 1])
        & (out[:, :, 2] > 0)
        & (out[:, :, 4] > 0)
    )
    return out, valid, n, np.quantile(lateness, [0.5, 0.99]) / 1000


def replay(qpath, tpath, day, capture=None):
    # All times in UTC microseconds. A strictly-through print implies the
    # historical queue was consumed, not that our full hypothetical size was.
    when = day.value // 1000 + (120 + 900 * np.arange(96)) * US
    arrival = when + 500000
    snap, good, nq, delay = snapshots(qpath, when)
    if capture is not None:
        capture.update(snap=snap, good=good, quotes=nq)
    dec, arr, end, five = snap
    mid = (dec[:, 1] + dec[:, 3]) / 2
    sums = np.zeros((2, 96, 2))
    nt = 0
    for z in pd.read_csv(
        tpath,
        compression="gzip",
        usecols=["timestamp", "side", "price", "amount"],
        chunksize=250000,
    ):
        nt += len(z)
        ts = z.timestamp.values
        j = np.searchsorted(arrival, ts, side="right") - 1
        use = (j >= 0) & (ts < arrival[j] + 60 * US) & (ts > arrival[j])
        for k, side in enumerate([1, -1]):
            u = use & (z.side.values == ("sell" if side == 1 else "buy"))
            ix = j[u]
            cmp = side * (dec[ix, 1 + 2 * k] - z.price.values[u])
            vol = z.amount.values[u]
            for m, mask in enumerate([cmp == 0, cmp > 0]):
                sums[k, :, m] += np.bincount(ix[mask], weights=vol[mask], minlength=96)
    out = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, side in enumerate([1, -1]):
            p = dec[:, 1 + 2 * k]
            qty = 50 / p
            post_reject = side * (p - arr[:, 3 - 2 * k]) >= 0
            changed = side * (arr[:, 1 + 2 * k] - p)
            # If a better level appeared, depth at our now inferior level
            # is unknown. Only through volume can qualify, not a touch.
            front = np.where(
                changed > 0,
                np.inf,
                np.where(
                    changed == 0, np.maximum(dec[:, 2 + 2 * k], arr[:, 2 + 2 * k]), 0
                ),
            )
            equal, through = sums[k].T
            valid = good[0] & good[1]
            accept = valid & ~post_reject
            queue = accept & ((through >= qty) | (equal >= front + qty))
            take = arr[:, 3 - 2 * k]
            x = pd.DataFrame(
                dict(
                    slot=np.arange(96),
                    side=side,
                    valid=valid,
                    reject=valid & post_reject,
                    spread_bp=np.where(
                        good[0], (dec[:, 3] - dec[:, 1]) * 10000 / mid, np.nan
                    ),
                    depth_usdt=np.where(good[0], dec[:, 2 + 2 * k] * p, np.nan),
                    take_depth_ok=valid & (take * arr[:, 4 - 2 * k] >= 50),
                    take_shortfall_bp=np.where(
                        valid, side * (take / mid - 1) * 10000, np.nan
                    ),
                    touch=accept & ((equal + through) > 0),
                    through=accept & (through >= qty),
                    queue=queue,
                    mark60_bp=np.where(
                        accept & good[2],
                        side * ((end[:, 1] + end[:, 3]) / 2 / p - 1) * 10000,
                        np.nan,
                    ),
                    mark300_bp=np.where(
                        accept & good[3],
                        side * ((five[:, 1] + five[:, 3]) / 2 / p - 1) * 10000,
                        np.nan,
                    ),
                )
            )
            out.append(x)
    a = pd.concat(out, ignore_index=True)
    assert (a.queue <= a.touch).all() and (a.through <= a.queue).all()
    return a, dict(quotes=nq, trades=nt, lag_ms=delay[0], lag99_ms=delay[1])


def summarize(a):
    v = a[a.valid]
    q = v[v.queue]
    miss = v[~v.queue & ~v.reject]
    return dict(
        attempts=len(a),
        valid=len(v),
        post_reject=v.reject.sum(),
        median_spread_bp=v.spread_bp.median(),
        p95_spread_bp=v.spread_bp.quantile(0.95),
        median_join_depth=v.depth_usdt.median(),
        take_depth_ok=v.take_depth_ok.mean(),
        mean_take_bp=v.take_shortfall_bp.mean(),
        p95_take_bp=v.take_shortfall_bp.quantile(0.95),
        touch=v.touch.mean(),
        queue=v.queue.mean(),
        through=v.through.mean(),
        fill60_bp=q.mark60_bp.mean(),
        miss60_bp=miss.mark60_bp.mean(),
        fill300_bp=q.mark300_bp.mean(),
        miss300_bp=miss.mark300_bp.mean(),
        fill60_n=q.mark60_bp.count(),
        miss60_n=miss.mark60_bp.count(),
    )


def main():
    (CACHE / "book").mkdir(exist_ok=True, parents=True)
    rows = []
    records = []
    detail = []
    for i, (day, sym, r) in enumerate(book_sample()):
        tag = f"{day:%Y-%m-%d}_{sym}"
        files = []
        for kind in ["book_ticker", "trades"]:
            f = f"book/{tag}_{kind}.csv.gz"
            m = raw((f, tardis_url(kind, day, sym)))
            rows.append(m)
            if m[2]:
                files.append(CACHE / f)
        if len(files) < 2:
            print("missing", tag, flush=True)
            continue
        target = CACHE / "book" / (tag + ".parquet")
        digest = sha256(
            Path(__file__).read_bytes() + str(rows[-2:]).encode()
        ).hexdigest()
        if (
            target.exists()
            and pd.read_parquet(target, columns=["digest"]).digest.eq(digest).all()
        ):
            a = pd.read_parquet(target)
            extra = {
                k: a[k].iloc[0] for k in ["quotes", "trades", "lag_ms", "lag99_ms"]
            }
        else:
            a, extra = replay(*files, day)
            a = a.assign(rank=r, day=day, symbol=sym, digest=digest, **extra)
            a.to_parquet(target, index=False)
        records.append(dict(day=day, symbol=sym, rank=r, **extra, **summarize(a)))
        detail.append(a)
        print(i, tag, len(a), a.valid.sum(), round(a.queue.mean(), 3), flush=True)
    manifest("book", rows)
    pd.DataFrame(records).to_csv(
        TABLE / "book_days.csv", index=False, float_format="%.8g"
    )
    b = pd.concat(detail, ignore_index=True)
    by = [dict(group="all", **summarize(b))]
    for k in ["rank", "side", "year"]:
        for label, g in b.groupby(b.day.dt.year if k == "year" else k):
            by.append(dict(group=f"{k}_{label}", **summarize(g)))
    pd.DataFrame(by).to_csv(TABLE / "book.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
