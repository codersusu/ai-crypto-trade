"""Independent NY8 forward paper worker. Public market data only."""

from __future__ import annotations

import argparse
import os
import time
import threading
import traceback
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor

from foundation import (
    F,
    M,
    ROOT,
    SPEC,
    DOC,
    START,
    Store,
    decision,
    session,
    sha,
    now,
    require,
    stamp,
    target,
)
from signals import seed, bootstrap, capture, decide, SEED_DIGEST
from public_feed import Public
from streams import closing_stream, wait_at
from ledger import accounts, initial
from monitor import Monitor, posted, settle, announce, price_check, close_report
from window import execute, prefix, opening_sizes


def current_build():
    files = (
        "foundation",
        "signals",
        "public_feed",
        "streams",
        "execution",
        "window",
        "comparator",
        "ledger",
        "monitor",
        "paper",
    )
    return {f: sha((ROOT / (f + ".py")).read_bytes()) for f in files}


def identity(s):
    seed()
    rec = dict(
        protocol=F["id"],
        spec=SPEC,
        doc=DOC,
        warmup=SEED_DIGEST,
        mode="public forward paper",
        initial=initial(),
    )
    if not s.get("identity"):
        require(
            not s.keys("decision") and not s.keys("result"),
            "existing unidentified ledger",
        )
        s.put("identity", dict(**rec, created=now()))
    require(
        all(s.get("identity")[k] == v for k, v in rec.items()), "other paper experiment"
    )


def kickoff(day):
    # Preflight starts 45 minutes before decision. A manual --once arms immediately.
    return decision(day) - 45 * M


def next_trade_day(d):
    while d.weekday() not in F["weekdays"]:
        d += timedelta(days=1)
    return d


def next_session(s, asof):
    open_days = [
        date.fromisoformat(k.split("/")[-1])
        for k in s.keys("start")
        if not s.get("result/" + k.split("/")[-1])
    ]
    require(len(open_days) <= 1, "multiple active sessions")
    if open_days:
        return open_days[0]
    day = max(START, session(asof))
    while s.get("result/" + str(day)):
        day += timedelta(days=1)
    return next_trade_day(day)


def prior_capital(s, day):
    earlier = [s.get(q) for q in s.keys("result") if q.split("/")[-1] < str(day)]
    if not earlier:
        return initial()
    prev = earlier[-1]
    require(
        not prev.get("blocked") and not prev.get("pending"),
        "risk review or funding pending",
    )
    return prev["closing"]


def decision_for(api, s, day):
    if old := s.get(f"decision/{day}"):
        return old
    if now() >= target(day):
        # Never backdate a signal for the observation account.
        return s.put(
            f"decision/{day}",
            dict(
                date=str(day),
                time=decision(day),
                entry=target(day),
                exit=target(day, True),
                reason="missed_window",
                selected=None,
                shadow=None,
                finished=now(),
            ),
        )
    ranking, hist = bootstrap(api, s, day)
    s.status(
        "armed",
        day=str(day),
        signal=stamp(decision(day)),
        entry=stamp(target(day)),
        exit=stamp(target(day, True)),
        symbols=len(ranking["rows"]),
    )
    closing_stream(s, day, ranking, decision(day))
    wait_at(decision(day) + 1000)
    opening = capture(api, s, day, ranking)
    return decide(api, s, day, ranking, hist, opening)


def observe_shadow(s, day, pick):
    """Diagnostics use a new public client and an isolated namespace, no NAV."""
    a = Public()
    root = prefix(day, True)
    t = pick["entry"]
    ticket = pick["shadow"]
    sizes = opening_sizes(ticket, initial())
    try:
        # Only the entry is sampled. This path has no balance and no exit obligation.
        execute(a, s, root, t, ticket, sizes, True, shadow=True)
    except Exception as e:
        print("SHADOW EXCLUDED", type(e).__name__, str(e)[:160], flush=True)


def run_selected(api, s, day, pick, capital):
    root = prefix(day)
    t = pick["entry"]
    deadline = pick["exit"]
    k = pick["selected"]
    sizes = opening_sizes(k, capital)
    levels = dict(
        day=str(day), symbol=k["symbol"], side=k["side"], reason=pick["reason"]
    )
    s.status("entering", **levels, entry=stamp(t), lots=sizes)
    with Monitor(Public(), s, root, k, capital, t):
        with ThreadPoolExecutor(max_workers=1) as optional:
            if pick.get("shadow") and now() < t - 20000:
                optional.submit(observe_shadow, s, day, pick)
            legs = execute(api, s, root, t, k, sizes, True)
        frame = s.get(f"{root}/frame/{t}") or {}
        announce(s, root, frame.get("mark"))
        balances = accounts(capital, k, legs, posted(s, root))
        remaining = {m: v["left"] for m, v in balances.items()}
        if any(remaining.values()):
            s.status("holding", **levels, exit=stamp(deadline), remaining=remaining)
            wait_at(deadline - 25000)
            s.status("reducing", **levels, exit=stamp(deadline), remaining=remaining)
            legs.extend(execute(api, s, root, deadline, k, remaining, False))
    s.status("checking", **levels)
    balances = accounts(capital, k, legs, posted(s, root))
    require(all(not x["left"] for x in balances.values()), "unclosed")
    if any(v["opened"] for v in balances.values()):
        end = max(v["end"] or t for v in balances.values())
        official = price_check(api, s, root, k, t, end)
        settle(api, s, root, k["symbol"], t, end + 1)
    else:
        official = dict(last=t, complete=True, bars=[])
    result = close_report(s, root, capital, k, legs, t, official)
    while result["pending"]:
        s.status("funding_pending", **levels, due=result["pending"])
        time.sleep(60)
        settle(api, s, root, k["symbol"], t, end + 1)
        result = close_report(s, root, capital, k, legs, t, official)
    return result


def run_day(s, day, build):
    require(day >= START and day.weekday() in F["weekdays"], "session date")
    name = f"result/{day}"
    if old := s.get(name):
        return old
    api = Public()
    capital = prior_capital(s, day)
    key = f"start/{day}"
    if not s.get(key):
        s.put(key, dict(day=str(day), capital=capital, build=build, time=now()))
    else:
        require(s.get(key)["capital"] == capital, "invalid restart capital")
        revisions = s.keys(f"revision/{day}")
        active = s.get(revisions[-1]) if revisions else s.get(key)
        if active["build"] != build:
            version = now()
            s.put(f"revision/{day}/{version}", dict(build=build, time=version))
    pick = decision_for(api, s, day)
    if pick["selected"]:
        result = run_selected(api, s, day, pick, capital)
    else:
        result = dict(closing=capital, pending=[], blocked=[], finished=now(), legs=0)
    final = s.put(
        name, dict(day=str(day), reason=pick["reason"], opening=capital, **result)
    )
    s.status(
        "finished",
        day=str(day),
        closing=final["closing"],
        reason=pick["reason"],
        blocked=final["blocked"],
    )
    return final


def pulse(s, stop):
    while not stop.is_set():
        s.put("status", dict(pid=os.getpid(), at=now()), replace=True)
        stop.wait(15)


def worker(s, once):
    with s.lock():
        identity(s)
        build = current_build()
        stop = threading.Event()
        th = threading.Thread(target=pulse, args=(s, stop), daemon=True)
        th.start()
        try:
            while True:
                d = next_session(s, now())
                if now() < kickoff(d) and not (once and d == session(now())):
                    s.status("idle", next_day=str(d), wake=stamp(kickoff(d)))
                    wait_at(kickoff(d))
                try:
                    run_day(s, d, build)
                    if once:
                        return
                except Exception as ex:
                    s.status(
                        "retry",
                        day=str(d),
                        error=type(ex).__name__,
                        detail=str(ex)[:220],
                    )
                    traceback.print_exc()
                    time.sleep(2 if -M < now() - decision(d) < M else 30)
        finally:
            stop.set()
            th.join(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state", default=os.getenv("NY8_HOME"), required=not os.getenv("NY8_HOME")
    )
    parser.add_argument(
        "--once", action="store_true", help="finish one session and exit"
    )
    args = parser.parse_args()
    worker(Store(args.state), args.once)


if __name__ == "__main__":
    main()
