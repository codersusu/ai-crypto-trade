"""Readiness probe and guarded startup for a future, independently hosted worker."""

from __future__ import annotations

import argparse
import os
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import median

from foundation import F, M, Store, START, SPEC, Invalid, encode, now, require, stamp
from paper import worker
from streams import Feed
from public_feed import Public


def percentile(nums, p):
    return sorted(nums)[min(len(nums) - 1, int((len(nums) - 1) * p))] if nums else None


def sample_quotes(seconds, symbols):
    """No state directory, signals, simulated orders or trades. Compare locations."""
    api = Public()
    directory, proof = api.info()
    require(
        1 <= len(symbols) <= 5
        and len(set(symbols)) == len(symbols)
        and all(a in directory for a in symbols),
        "choose up to five active USDT perpetuals",
    )
    clock = api.sync()
    end = now() // M * M - M
    api.bars(symbols[0], end - M, end)
    stats = {
        k: dict(ages=[], latencies=[], sequences=0, gaps=0, stale=0, probes=0)
        for k in symbols
    }
    with ExitStack() as context:
        feeds = {k: context.enter_context(Feed(k, end, clock)) for k in symbols}
        time.sleep(5)
        start = now()
        last = {}
        while now() - start < seconds * 1000:
            for k, feed in feeds.items():
                with feed.lock:
                    n = now() + clock["offset"]
                    available = [
                        x for x in feed.depth if max(x["rx"], x["T"], x["E"]) <= n
                    ]
                    rows = [
                        x
                        for x in available
                        if k not in last or x["rx"] >= last[k]["rx"]
                    ]
                    rec = stats[k]
                    for x in rows:
                        before = last.get(k)
                        if (
                            before
                            and before["conn"] == x["conn"]
                            and before["u"] >= x["u"]
                        ):
                            continue
                        if before and (
                            x["conn"] != before["conn"] or before["u"] != x["pu"]
                        ):
                            rec["gaps"] += 1
                        rec["sequences"] += 1
                        rec["latencies"].append(x["rx"] - x["E"])
                        last[k] = x
                    rec["probes"] += 1
                    if available:
                        age = n - min(
                            available[-1]["T"], available[-1]["E"], available[-1]["rx"]
                        )
                        rec["ages"].append(age)
                    if not available or age > F["stale_ms"]:
                        rec["stale"] += 1
            time.sleep(0.1)
        for k, feed in feeds.items():
            snap = feed.evidence()
            rec = stats[k]
            ages = rec.pop("ages")
            latencies = rec.pop("latencies")
            rec.update(
                mark_count=snap["events"].get("markPriceUpdate", 0),
                disconnects=len(snap["errors"]),
                age_p50=median(ages) if ages else None,
                age_p95=percentile(ages, 0.95),
                age_max=max(ages, default=None),
                receipt_p50=median(latencies) if latencies else None,
                receipt_p95=percentile(latencies, 0.95),
            )
    return dict(
        start=stamp(start),
        end=stamp(now()),
        label="diagnostic_only",
        ms=proof["ms"],
        clock=clock,
        stats=stats,
    )


def resume_source(path):
    require(path.is_dir(), "ledger path absent, restore the verified checkpoint first")
    s = Store(path)
    require(
        (s.get("identity") or {}).get("spec") == SPEC and s.get(f"start/{START}"),
        "missing original NY8 paper state; refusing a reset",
    )
    return s


def health(s):
    pulse = s.get("status")
    phase = s.get("health")
    age = now() - pulse["at"] if pulse else None
    owns = False
    try:
        with s.lock():
            pass
    except Invalid:
        owns = True
    v = s.get("live_mark")
    last = (v or {}).get("last")
    risk_age = now() - last["E"] if last else None
    stage = (phase or {}).get("stage")
    healthy = bool(
        owns
        and age is not None
        and 0 <= age < 45000
        and stage
        and stage not in ("retry", "funding_pending")
    )
    if stage == "holding" and (risk_age is None or risk_age >= 10000):
        healthy = False
    return dict(
        healthy=healthy,
        writer=owns,
        heartbeat_ms=age,
        stage=stage,
        last_mark_ms=risk_age,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    loc = cmd.add_parser(
        "probe", help="public latency diagnostic, never enrolls a simulated account"
    )
    loc.add_argument("--seconds", type=int, default=60)
    loc.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    for name in ("resume", "health"):
        p = cmd.add_parser(name)
        p.add_argument(
            "--state",
            type=Path,
            default=os.getenv("NY8_HOME"),
            required=not os.getenv("NY8_HOME"),
        )
    args = parser.parse_args()
    if args.action == "probe":
        require(5 <= args.seconds <= 600, "use a probe of 5 to 600 seconds")
        result = sample_quotes(args.seconds, args.symbols)
        print(encode(result).decode())
        if not all(
            q["sequences"] and q["mark_count"] and q["stale"] < q["probes"]
            for q in result["stats"].values()
        ):
            raise SystemExit(2)
        return
    s = resume_source(args.state)
    if args.action == "health":
        info = health(s)
        print(encode(info).decode())
        raise SystemExit(0 if info["healthy"] else 1)
    worker(s, False)


if __name__ == "__main__":
    main()
