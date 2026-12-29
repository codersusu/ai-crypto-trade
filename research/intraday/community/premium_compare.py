"""Compare the two pre-specified public REST polling schedules."""

from collections import defaultdict
import hashlib

import pandas as pd
from premium_clock import read, SYMBOLS, CHECK, now, OFFSETS, BLOCK
from premium_more import DEST, TIMES, SCHEDULE, read as additional
from premium_audit import compare, decision
from field import clock_fit
from public_data import T, SRC
from market import csv

BUDGETS = (10000, 20000, 30000, 45000, 62000)


def minute_rows(r):
    """Align the last one-minute candle of each five-minute block.

    Only bars keyed exactly at the boundary can confirm a new interval. Earlier
    closes move four minutes backwards to the matching five-minute bar label.
    """
    t = r["boundary"]
    return r | {
        "bars": [
            (k if k == t else k - 240000, v)
            for k, v in r["bars"]
            if k == t or (k < t and k % BLOCK == 240000)
        ]
    }


def at_deadline(group, lag, outbound):
    row = decision(group, lag, outbound)
    eligible = sorted(
        [r for r in group if 0 <= r["delay"] <= lag - outbound], key=lambda r: r["recv"]
    )
    for kind in ("visible", "recognized"):
        last = next((r for r in reversed(eligible) if r[kind]), None)
        row[kind + "_switch"] = int(
            bool(last) and last["live_rule"] != last["final_rule"]
        )
        row[kind + "_triggers"] = int(bool(last) and last["live_rule"] != 0)
    return row


def measure(samples):
    grouped = defaultdict(list)
    for r in samples:
        grouped[r["interval"], r["boundary"], r["symbol"]].append(r)
    for label, assets in (
        ("ranks", SYMBOLS[:3]),
        ("major", SYMBOLS[3:]),
        ("all", SYMBOLS),
    ):
        for period in (1, 5):
            for lag in BUDGETS:
                for outbound in (100, 500):
                    x = pd.DataFrame(
                        [
                            at_deadline(grouped[period, t, s], lag, outbound)
                            for t in TIMES
                            for s in assets
                        ]
                    )
                    fields = [k for k in x if k not in ("first", "last_used")]
                    yield dict(
                        group=label,
                        interval=period,
                        lag=lag,
                        outbound=outbound,
                        n=len(x),
                        **{k: x[k].sum() for k in fields},
                        first_n=x["first"].count(),
                        first_p50=x["first"].quantile(0.5),
                        first_p95=x["first"].quantile(0.95),
                    )


def main():
    if now() < CHECK:
        raise SystemExit("Waiting for the last independent historical query")
    data = read()
    history = {r["symbol"]: r for r in data["history"]}
    assert set(history) == set(SYMBOLS) and all(
        r["sent"] >= CHECK for r in history.values()
    )
    sync = clock_fit(
        pd.DataFrame(data["sync"], columns=["sent", "recv", "server", "period_ms"])
    )
    q = [(5, r) for r in data["sample"] if r["boundary"] in TIMES]
    assert all(r["offset"] in OFFSETS for _, r in q)
    other = list(additional())
    assert all(r["offset"] in SCHEDULE and SCHEDULE[r["offset"]] == i for i, r in other)
    samples = []
    for period, r in q + other:
        assert r["boundary"] in TIMES and r["symbol"] in SYMBOLS
        z = minute_rows(r) if period == 1 else r
        samples.append(compare(z, history[r["symbol"]], sync) | {"interval": period})
    rows = pd.DataFrame(samples).sort_values(["boundary", "symbol", "offset"])
    assert not rows[["boundary", "symbol", "offset"]].duplicated().any()
    csv(rows, T / "premium_extra_requests.csv.gz")
    receipts = []
    for path in sorted(DEST.glob("part_*.jsonl")):
        body = path.read_bytes()
        receipts.append(
            dict(
                file=path.name,
                bytes=len(body),
                sha256=hashlib.sha256(body).hexdigest(),
                requests=len(body.splitlines()),
            )
        )
    csv(pd.DataFrame(receipts), SRC / "premium_extra_capture.csv")
    result = pd.DataFrame(measure(samples))
    csv(result, T / "premium_extra.csv")
    print(result.query("group=='all' and outbound==100").to_string(index=False))


if __name__ == "__main__":
    main()
