"""Frozen decision clock, active-membership history and public opening bars."""

from __future__ import annotations

import gzip
import json
from datetime import date
from statistics import median

from foundation import (
    F,
    M,
    MAJORS,
    ROOT,
    decision,
    now,
    require,
    sha,
    target,
    weekdays,
)
from public_feed import parallel, prepare
from streams import confirms, wait_at

SEED_DIGEST = "5934b594e74f61d7fde4359ec7ff949c244ded89eb67133495cb35444c78cd5b"
SEED_LAST = date(2026, 12, 25)


def seed():
    raw = gzip.decompress((ROOT / "warmup.json.gz").read_bytes())
    require(sha(raw) == SEED_DIGEST, "seed differs")
    j = json.loads(raw)
    require(max(j["obs"]) == str(SEED_LAST), "seed end")
    return j


def inspect_opening(bars, end):
    n = F["bars"]
    require(
        len(bars) == n
        and all(int(v[0]) == end + (j - n) * M for j, v in enumerate(bars)),
        "missing opening bar",
    )
    start = float(bars[-1 - F["lookback"]][4])
    close = float(bars[-1][4])
    count = sum(float(x[5]) > 0 and int(x[8]) > 0 for x in bars)
    return dict(
        start=start,
        close=close,
        bars=count,
        change=close / start - 1 if count == n else None,
    )


def capture(api, s, day, ranking, warm=False):
    key = f"opening/{day}"
    done = s.get(key)
    if done:
        return done
    end = decision(day)
    require(end <= now(), "decision time ahead")
    closed = (s.get(f"closes/{day}") or {}).get("closed", {})
    if not warm:
        wait_at(end + 10000)

    def fetch(q):
        k = q["symbol"]
        try:
            rows, meta = api.bars(k, end - F["bars"] * M, end)
            if not warm:
                final = closed.get(k)
                if not final or not rows or not confirms(final, rows[-1]):
                    wait_at(end + 19000)
                    check, second = api.bars(k, end - F["bars"] * M, end)
                    require(
                        check
                        and (confirms(final, check[-1]) if final else check == rows),
                        "unconfirmed opening bar",
                    )
                    rows = check
                    meta = dict(**second, first=meta)
                meta["verified_by"] = "closed_stream" if final else "stable_REST"
            z = inspect_opening(rows, end)
            return k, dict(**z, onboard=q["info"]["onboard"], evidence=meta, rows=rows)
        except Exception as e:
            return k, dict(
                change=None, error=str(e)[:200], onboard=q["info"]["onboard"]
            )

    data = dict(parallel(ranking["rows"], fetch, 6))
    missing = [k for k, q in data.items() if "error" in q]
    if warm:
        require(not missing, "incomplete warmup " + str(missing))
    return s.put(
        key,
        dict(
            day=str(day),
            warm=warm,
            end=end,
            finished=now(),
            items=data,
            missing=missing,
        ),
    )


def bootstrap(api, s, day):
    """The warm series has membership and returns, never account P&L or predictions."""
    prior = weekdays(day, F["memory"])
    starter = seed()
    want = [d for d in prior + [day] if d > SEED_LAST and s.get(f"rank/{d}") is None]
    for i in range(0, len(want), 5):
        prepare(api, s, want[i : i + 5])
    history = []
    for d in prior:
        if str(d) in starter["obs"]:
            hist = starter["obs"][str(d)]
        else:
            rec = capture(api, s, d, s.get(f"rank/{d}"), warm=True)
            hist = {k: r["change"] for k, r in rec["items"].items()}
        history.append((d, hist))
    return s.get(f"rank/{day}"), history


def changes(s, day):
    starter = seed()
    hist = []
    for d in weekdays(day, F["memory"]):
        if str(d) in starter["obs"]:
            values = starter["obs"][str(d)]
        else:
            rec = s.get(f"opening/{d}")
            require(rec is not None, "warmup unavailable " + str(d))
            values = {k: r["change"] for k, r in rec["items"].items()}
        hist.append((d, values))
    return hist


def select(rows, hist):
    """Pure selection, before the fallback-only range test."""
    symbols = [r["symbol"] for r in rows]
    require(
        tuple(symbols[:2]) == MAJORS
        and len(set(symbols)) == len(symbols) == F["seats"],
        "pool order",
    )
    require(len(hist) <= F["memory"], "history size")
    scored = []
    for r in rows:
        k = r["symbol"]
        past = [
            abs(v[k])
            for d, v in hist
            if v.get(k) is not None and decision(d) > r.get("onboard", 0)
        ]
        usable = past[-F["min_history"] :]
        mature = len(usable) == F["min_history"] and median(usable) > 0
        change = r["change"]
        enough = change is not None and abs(change) >= F["threshold"]
        scored.append(
            dict(symbol=k, change=change, prior=len(past), mature=mature, hit=enough)
        )

    def pick(candidates):
        return max(candidates, key=lambda q: abs(q["change"]), default=None)

    major = pick(a for a in scored[:2] if a["hit"])
    extra = pick(a for a in scored[2:] if a["hit"] and a["mature"])
    complete = all(a["change"] is not None for a in rows[:2])
    if not complete:
        return dict(primary=None, alt=None, scored=scored, reason="incomplete_major")
    if any("error" in a for a in rows[2:]):
        extra = None
        if not major:
            return dict(primary=None, alt=None, scored=scored, reason="incomplete_pool")
    return dict(
        primary=major,
        alt=extra,
        scored=scored,
        reason="major" if major else ("fallback" if extra else "no_signal"),
    )


def route(choice, ratio):
    if choice["primary"]:
        return choice["primary"], "major"
    if choice["alt"]:
        if ratio is None:
            return None, "missing_range"
        if ratio >= F["range_limit"]:
            return None, "range_filter"
        return choice["alt"], "fallback"
    return None, choice["reason"]


def risk(api, s, day, k):
    key = f"range/{day}"
    if old := s.get(key):
        require(old["symbol"] == k, "different risk candidate")
        return old
    end = decision(day)
    bars, m = api.bars(k, end - F["range_minutes"] * M, end, timeout=4, tries=2)
    require(len(bars) == F["range_minutes"], "short range window")
    opening = s.get(f"opening/{day}")["items"][k]["rows"]
    require(
        all(a[:11] == b[:11] for a, b in zip(bars[-len(opening) :], opening)),
        "range contradicts signal bars",
    )
    hi = max(float(q[2]) for q in bars)
    lo = min(float(q[3]) for q in bars)
    return s.put(
        key,
        dict(
            symbol=k,
            high=hi,
            low=lo,
            ratio=hi / lo,
            evidence=m,
            prices=[[int(q[0]), q[2], q[3]] for q in bars],
        ),
    )


def decide(api, s, day, ranking, hist, opening):
    """Issue one immutable decision. Later calls never revise a late or missed entry."""
    key = f"decision/{day}"
    if ready := s.get(key):
        return ready
    require(
        all(d < day for d, _ in hist) and len(hist) == F["memory"],
        "invalid warmup horizon",
    )
    scheduled = target(day)
    ordered = ranking["rows"]
    obs = opening["items"]
    pick = select([dict(symbol=q["symbol"], **obs[q["symbol"]]) for q in ordered], hist)
    result = dict(
        date=str(day),
        time=decision(day),
        entry=scheduled,
        exit=target(day, True),
        rank_input=ranking["evidence"],
        signal=pick,
        selected=None,
        shadow=None,
    )
    ratio = None
    if pick["alt"] and (not pick["primary"] or now() < scheduled - 35000):
        try:
            ratio = risk(api, s, day, pick["alt"]["symbol"])["ratio"]
        except Exception as ex:
            result["range_problem"] = str(ex)[:200]
    ticket, reason = route(pick, ratio)
    result.update(ratio=ratio, reason=reason)
    if ticket is not None:
        fresh, proof = api.info()
        result["venue_time"] = proof

        def usable(a):
            k = a["symbol"]
            saved = next(r["info"] for r in ordered if r["symbol"] == k)
            v = fresh.get(k)
            # Exchange state is a hard safety check even if a notice has just appeared.
            if (
                not v
                or not v["ioc"]
                or v["onboard"] != saved["onboard"]
                or v["expiry"] <= target(day, True) + M
            ):
                return None
            return dict(
                **a, side=1 if a["change"] > 0 else -1, close=obs[k]["close"], info=v
            )

        result["selected"] = usable(ticket)
        if result["selected"] is None:
            result["reason"] = "venue_block"
        if (
            reason == "major"
            and ratio is not None
            and ratio < F["range_limit"]
            and result["selected"]
        ):
            result["shadow"] = usable(pick["alt"])
    result["finished"] = now()
    if result["finished"] >= scheduled:
        result.update(reason="late_signal", selected=None, shadow=None)
    return s.put(key, result)
