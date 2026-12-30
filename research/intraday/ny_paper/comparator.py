"""Minute and aggressor flow evidence, fetched strictly after the minute ends."""

from __future__ import annotations

import math
from foundation import M, now, require, encode, sha, Invalid
from streams import wait_at, confirms


def reconcile(tape, bar):
    """Report differences in both directions. Each exchange series is kept separate."""
    totals = [float(bar[j]) for j in (5, 7, 9, 10)]
    rows = [r for r in tape if r[4] > 0]
    sums = [
        math.fsum(r[3] for r in tape),
        math.fsum(r[2] * r[3] for r in tape),
        math.fsum(r[3] for r in rows),
        math.fsum(r[2] * r[3] for r in rows),
    ]
    deltas = [v - q for v, q in zip(sums, totals)]
    seq = all(a[1] + 1 == b[1] and a[0] <= b[0] for a, b in zip(tape, tape[1:]))
    return dict(
        count=len(tape),
        ordered=seq,
        minute=totals,
        print_sums=sums,
        differences=deltas,
        matches=seq
        and all(abs(x) <= max(1e-7, 1e-8 * y) for x, y in zip(deltas, totals)),
        digest=sha(encode(tape)),
    )


def observe(api, symbol, t, first, live=None):
    """No signal or BOOK code accepts this object as a market input."""
    wait_at(t + M + 15000)
    obs = dict(symbol=symbol, start=t, first=first)
    try:
        bars, source = api.bars(symbol, t - M, t + M)
        require(len(bars) == 2 and int(bars[-1][0]) == t, "missing comparator bars")
        closures = (live or {}).get("closed", {})
        if (
            not closures
            or str(t) not in closures
            or any(
                str(a[0]) in closures and not confirms(closures[str(a[0])], a)
                for a in bars
            )
        ):
            wait_at(t + M + 27000)
            check, second = api.bars(symbol, t - M, t + M)
            require(len(check) == 2, "incomplete comparator bars")
            for a, b in zip(bars, check):
                c = closures.get(str(b[0]))
                require(confirms(c, b) if c else a == b, "unconfirmed comparator bar")
            bars = check
            source = dict(**second, first=source)
        obs.update(bars=bars, source=source, closures=len(closures))
    except Exception as e:
        return dict(**obs, error=str(e)[:200], finalized=now())
    if not first:
        return dict(**obs, finalized=now())
    web = []
    if live:
        require(
            live["symbol"] == symbol and live["start"] == t, "different trade stream"
        )
        web = [r[:5] for r in live["trades"] if t <= r[0] < t + M]
        obs["websocket"] = reconcile(web, bars[-1])
    try:
        tape, proof = api.prints(symbol, t, t + M)
        quality = reconcile(tape, bars[-1])
        obs.update(
            rest=quality,
            trade_source=proof,
            ws_equals_rest=web == tape if live else None,
            trades=tape,
            source_used="REST",
        )
        if not (
            quality["matches"] or (quality["ordered"] and live and web == tape and tape)
        ):
            raise Invalid("unverified print coverage")
    except Exception as e:
        obs["rest_problem"] = str(e)[:200]
        if live and obs["websocket"]["matches"]:
            obs.update(trades=web, source_used="WS")
        else:
            obs["trade_error"] = "FLOW unavailable: " + obs["rest_problem"]
    return dict(**obs, finalized=now())
