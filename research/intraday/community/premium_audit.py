"""Was a complete, stable set of three closed premium candles observable?"""

from collections import defaultdict
import hashlib
import numpy as np
import pandas as pd

from field import clock_fit
from market import csv
from premium_clock import (
    BLOCK,
    CHECK,
    DEST,
    LAGS,
    OFFSETS,
    SYMBOLS,
    TIMES,
    URL,
    read,
    now,
)
from public_data import T, SRC


def compare(r, ref, probes):
    """Only clock measurements known at send are admissible."""
    t, s = r["boundary"], r["symbol"]
    prior = probes[probes.recv <= r["sent"]]
    if prior.empty:
        raise ValueError("no prior calibration")
    probe = prior.iloc[-1]
    arrival = r["recv"] - t + probe.offset
    target = [t - i * BLOCK for i in [3, 2, 1]]
    data = dict(r["bars"])
    value = all(j in data for j in target)
    certified = value and t in data
    final = dict(ref["bars"])
    assert all(j in final for j in target)
    errors = [abs(float(data[j]) - float(final[j])) for j in target if j in data]
    bars = sum(e > 1e-12 for e in errors)

    def threshold(bars):
        avg = np.mean([float(bars[j]) for j in target])
        return int(-np.sign(avg)) if abs(avg) >= 0.003 else 0

    error = (
        np.mean([float(data[j]) - float(final[j]) for j in target]) if value else np.nan
    )
    return dict(
        boundary=t,
        symbol=s,
        offset=r["offset"],
        status=r["status"],
        sent=r["sent"],
        recv=r["recv"],
        weight=r["weight"],
        elapsed=r["elapsed"],
        size=r["size"],
        sha256=r["sha256"],
        calibrated=int(probe.recv),
        correction=probe.offset,
        uncertainty=probe.uncertainty,
        delay=arrival,
        seen=len(errors),
        visible=int(value),
        recognized=int(certified),
        revisions=bars,
        average_delta_bp=1e4 * error,
        live_rule=threshold(data) if value else None,
        final_rule=threshold(final),
        quarter=int(t % (3 * BLOCK) == 0),
        max_error_bp=1e4 * max(errors, default=0.0),
    )


def decision(rows, lag, outbound):
    """Most recent known version at the deadline, including uncorrected revisions."""
    cut = lag - outbound
    ordered = sorted(rows, key=lambda x: x["recv"])
    assert len({r["offset"] for r in rows}) == len(rows)
    closed = [r for r in ordered if r["delay"] >= 0 and r["recognized"]]
    seen = [r for r in ordered if 0 <= r["delay"] <= cut and r["visible"]]
    available = [r for r in closed if r["delay"] <= cut]
    latest = next(iter(available[::-1]), None)
    return dict(
        attempts=len(rows),
        errors=sum(r["status"] != "ok" for r in rows),
        visible=int(bool(seen)),
        recognized=int(bool(available)),
        lower=int(
            any(
                r["delay"] + r["uncertainty"] <= cut and r["delay"] >= r["uncertainty"]
                for r in closed
            )
        ),
        upper=int(any(r["delay"] - r["uncertainty"] <= cut for r in closed)),
        revised=int(bool(latest) and latest["revisions"] > 0),
        visible_revised=int(bool(seen) and seen[-1]["revisions"] > 0),
        first=closed[0]["delay"] if closed else np.nan,
        last_used=latest["delay"] if latest else np.nan,
    )


def measure(samples, times=TIMES):
    grouped = defaultdict(list)
    for r in samples:
        grouped[r["boundary"], r["symbol"]].append(r)
    out = []
    for group, symbols in (
        ("ranks", SYMBOLS[:3]),
        ("major", SYMBOLS[3:]),
        ("all", SYMBOLS),
    ):
        for lag in LAGS:
            for outbound in (0, 100, 500):
                x = pd.DataFrame(
                    [
                        decision(grouped[t, s], lag, outbound)
                        for t in times
                        for s in symbols
                    ]
                )
                fields = [
                    "attempts",
                    "errors",
                    "visible",
                    "recognized",
                    "lower",
                    "upper",
                    "revised",
                    "visible_revised",
                ]
                out.append(
                    dict(
                        group=group,
                        lag=lag,
                        outbound=outbound,
                        n=len(x),
                        **{k: x[k].sum() for k in fields},
                        first_n=x["first"].count(),
                        first_p50=x["first"].quantile(0.5),
                        first_p95=x["first"].quantile(0.95),
                        last_used_p50=x["last_used"].quantile(0.5),
                    )
                )
    return pd.DataFrame(out)


def main():
    if now() < CHECK:
        raise SystemExit("Timing experiment is not yet complete")
    data = read()
    history = {r["symbol"]: r for r in data["history"]}
    assert set(history) == set(SYMBOLS) and len(data["history"]) == len(history)
    assert all(r["status"] == "ok" and r["sent"] >= CHECK for r in history.values())
    sync = clock_fit(
        pd.DataFrame(data["sync"], columns=["sent", "recv", "server", "period_ms"])
    )
    assert len(sync) and sync["uncertainty"].max() < 5000
    samples = [compare(r, history[r["symbol"]], sync) for r in data["sample"]]
    assert all(
        r["symbol"] in SYMBOLS and r["boundary"] in TIMES and r["offset"] in OFFSETS
        for r in samples
    )
    results = measure(samples)
    receipts = [
        dict(
            symbol=s,
            sent=r["sent"],
            recv=r["recv"],
            url=URL.format(s, len(TIMES) + 6),
            bytes=r["size"],
            sha256=r["sha256"],
            bars=len(r["bars"]),
        )
        for s, r in sorted(history.items())
    ]
    files = []
    for p in sorted(DEST.glob("part_*.jsonl")):
        data = p.read_bytes()
        files.append(
            dict(
                file=p.name,
                bytes=len(data),
                lines=len(data.splitlines()),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    csv(pd.DataFrame(files), SRC / "premium_capture.csv")
    csv(pd.DataFrame(receipts), SRC / "premium_history.csv")
    csv(sync, T / "premium_sync.csv")
    csv(
        pd.DataFrame(samples).sort_values(["boundary", "symbol", "offset"]),
        T / "premium_requests.csv.gz",
    )
    csv(results, T / "premium_visibility.csv")
    intervals = []
    for label, ts in (("earlier", TIMES[:-7]), ("last_seven", TIMES[-7:])):
        q = pd.DataFrame(
            [r for r in samples if r["boundary"] in ts and r["status"] == "ok"]
        )
        dur = q.recv - q.sent if not q.empty else pd.Series(dtype=float)
        intervals.append(
            measure(samples, ts).assign(
                window=label,
                combined_p50=dur.quantile(0.5),
                combined_p95=dur.quantile(0.95),
            )
        )
    csv(pd.concat(intervals), T / "premium_segments.csv")
    print(results.query("group=='all' and outbound==100").to_string(index=False))


if __name__ == "__main__":
    main()
