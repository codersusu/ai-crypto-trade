"""Read-only, offline validation and replay of each sealed NY8 observation."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from comparator import reconcile
from execution import MODELS, book, controls, paired
from foundation import F, M, Store, decision, require, target, encode, SPEC, DOC
from ledger import accounts, funding_event, initial
from monitor import posted, close_report
from paper import current_build
from public_feed import resolve_ranks
from signals import seed, changes, select, route, inspect_opening
from streams import confirms
from window import prefix, opening_sizes, get_legs


def check_signal(s, day, pick):
    require(
        pick["time"] == decision(day)
        and pick["entry"] == target(day)
        and pick["exit"] == target(day, True),
        "signal clock",
    )
    if pick["reason"] == "missed_window":
        require(not pick["selected"] and pick["finished"] >= target(day), "backfill")
        return
    rank = s.get("rank/" + str(day))
    panel = s.get(rank["evidence"])
    ranking = resolve_ranks([day], panel)[day]
    require(all(rank[k] == v for k, v in ranking.items()), "rank differs")
    opening = s.get(f"opening/{day}")
    require(
        not opening["warm"] and opening["end"] == decision(day), "non-live opening data"
    )
    require(rank["received"] <= opening["finished"] <= pick["finished"], "ordering")
    final = s.get(f"closes/{day}")["closed"]
    data = []
    for q in rank["rows"]:
        sym = q["symbol"]
        rec = opening["items"][sym]
        if "rows" in rec:
            numbers = inspect_opening(rec["rows"], decision(day))
            require(all(rec[k] == v for k, v in numbers.items()), "signal bar replay")
            evidence = rec["evidence"]
            require(
                decision(day) <= evidence["received"] <= opening["finished"],
                "late or premature input",
            )
            if evidence.get("verified_by") == "closed_stream":
                require(
                    confirms(final[sym], rec["rows"][-1]), "closing stream mismatch"
                )
            else:
                require(
                    "first" in evidence and evidence["first"]["sha"] == evidence["sha"],
                    "missing stable REST observations",
                )
        else:
            require(
                rec.get("error") and rec.get("change") is None, "silent missing bar"
            )
        data.append(dict(symbol=sym, **rec))
    scored = select(data, changes(s, day))
    require(pick["signal"] == scored, "scored pool mismatch")
    if pick["ratio"] is not None:
        z = s.get(f"range/{day}")
        require(
            z["symbol"] == scored["alt"]["symbol"]
            and len(z["prices"]) == F["range_minutes"],
            "range symbol",
        )
        high = max(float(q[1]) for q in z["prices"])
        low = min(float(q[2]) for q in z["prices"])
        require(
            all(
                a[0] == decision(day) - (F["range_minutes"] - j) * M
                for j, a in enumerate(z["prices"])
            ),
            "range times",
        )
        require(
            high / low == pick["ratio"]
            and z["evidence"]["received"] <= pick["finished"],
            "range replay",
        )
    winner, reason = route(scored, pick["ratio"])
    if pick["selected"]:
        ticket = pick["selected"]
        require(
            pick["finished"] < pick["entry"]
            and reason == pick["reason"]
            and winner
            and all(ticket[k] == v for k, v in winner.items()),
            "decision replay",
        )
        require(
            ticket["side"] == (1 if winner["change"] > 0 else -1)
            and ticket["close"] == opening["items"][ticket["symbol"]]["close"],
            "direction or size price",
        )
        require(
            ticket["info"]["symbol"] == ticket["symbol"]
            and ticket["info"]["ioc"]
            and ticket["info"]["expiry"] > pick["exit"] + M,
            "active contract",
        )
    else:
        require(
            pick["reason"] in (reason if not winner else "venue_block", "late_signal"),
            "dropped winner",
        )


def check_orders(s, root, ticket, capital, entry, exit_time, closed=False):
    sizes = opening_sizes(ticket, capital)
    info = ticket["info"]
    symbol = ticket["symbol"]
    ref = ticket["close"]
    legs = get_legs(s, root)
    prints = paired_count = 0
    notices = []
    for j, z in enumerate(legs):
        t = z["t"]
        first = j <= 1
        opening = j == 0
        expected = entry if opening else exit_time + (j - 1) * M
        require(
            z["opening"] == opening and z["first"] == first and t == expected,
            "order timeline",
        )
        require(
            z["sizes"] == sizes
            and set(z["orders"]) == {m for m, q in sizes.items() if q},
            "intent mismatch",
        )
        obs = s.get(f"{root}/obs/{t}")
        require(
            obs["finalized"] >= t + M and obs["start"] == t and obs["symbol"] == symbol,
            "causal controls",
        )
        side = ticket["side"] * (1 if opening else -1)
        if "trades" in obs and not obs.get("trade_error"):
            tape = obs["trades"]
            require(all(t <= a[0] < t + M for a in tape), "future print")
            stats = reconcile(tape, obs["bars"][1])
            require(
                stats["ordered"]
                and stats
                == obs["rest" if obs["source_used"] == "REST" else "websocket"],
                "saved print sequence",
            )
            prints += len(tape)
            if not stats["matches"]:
                notices.append(
                    [t, "aggregates differ from minute", stats["differences"]]
                )
            if obs.get("ws_equals_rest") is not None:
                live = s.get(f"{root}/tape/{t}")
                web = [r[:5] for r in live["trades"] if t <= r[0] < t + M]
                if obs["source_used"] == "REST":
                    require((tape == web) == obs["ws_equals_rest"], "stream/REST audit")
                if not obs["ws_equals_rest"]:
                    notices.append([t, "WS and REST differ"])
        if obs.get("error") or obs.get("trade_error"):
            notices.append([t, "incomplete control"])
        if sizes["BOOK"]:
            intent = s.get(f"{root}/intent/{t}")
            require(
                intent
                == dict(
                    symbol=symbol,
                    t=t,
                    opening=opening,
                    first=first,
                    side=side,
                    lots=sizes["BOOK"],
                ),
                "recorded intent",
            )
            frame = s.get(f"{root}/frame/{t}")
            require(frame["planned"] == t + F["scheduled_offset_ms"], "wrong IOC time")
            v = book(info, ref, sizes["BOOK"], side, opening, frame)
            require(
                v == z["orders"]["BOOK"] == s.get(f"{root}/book/{t}"), "BOOK replay"
            )
            if v["status"] == "missing":
                notices.append([t, "no live fill evidence", v["problem"]])
            else:
                require(
                    frame["contract"]["evidence"]["received"] + frame["clock"]["offset"]
                    <= frame["sent"],
                    "late contract snapshot",
                )
            p = paired(info, ref, v, obs, opening, first)
            require(p == z["matched"], "comparison replay")
            paired_count += int(p["quantity_valid"])
        else:
            require(not z["matched"], "no matching intent")
        for m in MODELS[1:]:
            if sizes[m]:
                ref_fill = controls(m, info, ref, sizes[m], side, opening, obs, first)
                require(z["orders"][m] == ref_fill, m + " replay")
        sizes = {
            m: (
                z["orders"][m]["lots"] if opening else sizes[m] - z["orders"][m]["lots"]
            )
            if m in z["orders"]
            else 0
            for m in MODELS
        }
    if closed:
        require(not any(sizes.values()), "exposure outstanding")
        require(
            len(s.keys(root + "/book")) == sum("BOOK" in x["orders"] for x in legs),
            "orphan book",
        )
    for path in s.keys(root + "/funds"):
        v = s.get(path)
        require(
            funding_event(v["row"]) == v["event"] and v["row"]["symbol"] == symbol,
            "bill replay",
        )
    totals = accounts(capital, ticket, legs, posted(s, root))
    for m in MODELS:
        if legs:
            require(totals[m]["left"] == sizes[m], "net position")
    return dict(
        legs=len(legs), prints=prints, paired_orders=paired_count, notices=notices
    )


def audit(s):
    seed()
    identity = s.get("identity")
    require(
        identity["spec"] == SPEC
        and identity["doc"] == DOC
        and identity["initial"] == initial(),
        "wrong study",
    )
    capital = initial()
    trials = []
    current = current_build()
    for path in s.keys("start"):
        start = s.get(path)
        day = date.fromisoformat(start["day"])
        require(
            day.weekday() in F["weekdays"] and start["capital"] == capital,
            "balance roll",
        )
        pick = s.get(f"decision/{day}")
        final = s.get(f"result/{day}")
        changeset = [s.get(q) for q in s.keys(f"revision/{day}")]
        active = changeset[-1] if changeset else start
        previous = start
        versions = []
        for record in changeset:
            versions.append(
                dict(
                    time=record["time"],
                    files=sorted(
                        k
                        for k in record["build"]
                        if record["build"][k] != previous["build"].get(k)
                    ),
                )
            )
            previous = record
        meta = dict(
            day=str(day),
            closed=bool(final),
            current_code=active["build"] == current,
            revisions=versions,
        )
        trials.append(meta)
        if not pick:
            require(not final, "missing decision")
            meta["reason"] = "pending"
            continue
        meta["reason"] = pick["reason"]
        check_signal(s, day, pick)
        if k := pick["selected"]:
            root = prefix(day)
            meta.update(
                check_orders(
                    s, root, k, capital, pick["entry"], pick["exit"], bool(final)
                )
            )
            if final:
                bars = s.get(root + "/audit_marks") or dict(complete=True, bars=[])
                rebuilt = close_report(
                    s, root, capital, k, get_legs(s, root), pick["entry"], bars
                )
                require(
                    all(
                        final[name] == val
                        for name, val in rebuilt.items()
                        if name != "finished"
                    ),
                    "closing ledger",
                )
                capital = final["closing"]
        elif final:
            require(
                final["closing"] == capital and not get_legs(s, prefix(day)), "cash day"
            )
        if final:
            require(
                final["reason"] == pick["reason"]
                and final["opening"] == start["capital"],
                "result linkage",
            )
    return dict(protocol=F["id"], sessions=trials, closed_balances=capital)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", required=True, type=Path)
    args = p.parse_args()
    require(args.state.is_dir(), "state not found")
    print(encode(audit(Store(args.state))).decode())
