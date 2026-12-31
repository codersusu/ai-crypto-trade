"""Financial and timing invariants for the primary execution boundary."""

from copy import deepcopy

import pytest

from paper import BOOKS, DAY, HOUR, bookfill
from paper.bookfill import (
    DEPTH_AT,
    MODEL,
    START,
    F,
    allocation,
    replay_all,
    replay_window,
)
from paper.engine import commit_window, finalize, initial, ledger_day, schedule
from paper.ledger import book, replay, trade
from paper.monitor import shortfall

K = "AUSDT"
T = START + 2 * HOUR


def plans(weights, day=START):
    s = initial(day)
    raw = {name: weights.copy() for name in BOOKS}
    sig = dict(
        day=day - 2 * DAY,
        targets=raw,
        listings={k: 9 for k in weights},
        eligible=120,
        hot=[],
        groups={},
        strong=False,
        strength=None,
        prior=None,
    )
    rules = {
        k: dict(id=9, status="TRADING", end=day + DAY, step=0.1, min=5, min_qty=0.1, max=1e6)
        for k in weights
    }
    schedule(
        s,
        day,
        sig,
        dict(day=day - DAY, adv=dict.fromkeys(weights, 1e7)),
        rules,
        dict.fromkeys(weights, 10),
    )
    commit_window(s, "add", rules, day + 2 * HOUR + 30)
    return s


def snap(ts, mid=10):
    return dict(
        observed=ts,
        received=ts - 20,
        exchange=ts - 80,
        seq=8,
        anchor=7,
        gaps=0,
        bids=[[mid * 0.999, 10]],
        asks=[[mid * 1.001, 10]],
    )


class Observations:
    def __init__(self, names=(K,)):
        self.data = {}
        for j, at in enumerate(DEPTH_AT):
            stamp = (T + at) * 1000
            self.data["probe_inputs", j] = {
                k: dict(arrival=snap(stamp), active=snap(stamp + 500), trades=[]) for k in names
            }
            self.data["f_marks", j] = dict(
                at=stamp, values={k: dict(ts=stamp / 1000, price=10) for k in names}
            )

    def recent(self, kind, start, end):
        assert start == end == T
        return [(T, str(j), row) for (a, j), row in self.data.items() if a == kind]


def test_cutover_short_caps_leave_longs_and_cf_and_signal_alone():
    w = {K: 0.19, "X": -0.13, "Y": -0.12, "Z": -0.08, "U": -0.09, "V": -0.06}
    targets = {n: dict(w) for n in BOOKS}
    new = allocation(START, targets)
    assert new["f_raw"] == w == targets[F]
    assert all(new["targets"][n] == w for n in BOOKS if n != F)
    assert new["targets"][F][K] == 0.19
    assert min(new["targets"][F].values()) >= -0.07
    assert sum(min(0, x) for x in new["targets"][F].values()) == pytest.approx(-0.25)
    old = plans({K: -0.14}, START - DAY)
    assert old["pending"][F][0]["delta"] == -14
    assert all(not old["pending"][name][0].get("model") for name in BOOKS)
    assert replay_all(None, old, T) == {}
    assert replay_window(None, old, T) == {}
    s = plans({K: -0.14})
    assert s["pending"][F][0]["delta"] == -7 and s["pending"][F][0]["model"] == MODEL
    assert s["pending"]["CF_guard"][0]["delta"] == -14
    assert all(s["pending"][name][0]["model"] == MODEL for name in BOOKS)
    filled = replay_all(Observations(), s, T)
    for name in BOOKS:
        q = sum(r["qty"] for r in filled[name][K])
        if name == F:
            assert 0 < q <= 7
        else:
            assert q == pytest.approx(14)


def test_independent_prices_fees_restoration_and_no_hourly_cap():
    s = plans({K: 0.1})
    obs = Observations()
    empty = deepcopy(s)
    parts = replay_all(obs, s, T)
    assert s == empty
    prices = {K: dict(low=9.95, high=10.05, close=10)}
    events, fills, _ = finalize(s, T, {K: dict(size=12000, price=11)}, prices, parts)
    f = fills[F][0]
    assert (f["qty"], f["price"], f["fee"]) == pytest.approx((10, 10.01, 100.1 * 0.0005))
    assert f["vwap"] == 11
    assert all(fills[n][0] == f for n in BOOKS)
    assert len({id(fills[n][0]["children"]) for n in BOOKS}) == len(BOOKS)
    r = book()
    for name, e in events:
        if name == F:
            replay(r, e)
    assert r == s["books"][F]
    daily = ledger_day(s, {K: 10})
    assert all(daily[n] == daily[F] for n in BOOKS)
    z = daily[F]
    assert z["slippage"] == pytest.approx(0.10)
    assert z["nav"] == pytest.approx(1000 - 0.10 - f["fee"])
    assert "slippage" not in ledger_day(s, {K: 10})[F]


def test_slot_loss_stale_and_limited_depth_reconcile_without_fallback():
    s = plans({K: 0.1})
    o = s["pending"][F][0]
    db = Observations()
    del db.data["probe_inputs", 0]
    db.data["probe_inputs", 1][K]["active"]["exchange"] -= 4000
    db.data["probe_inputs", 2][K]["active"]["asks"] = [[10.005, 1.05], [10.025, 20]]
    db.data["probe_inputs", 3][K]["active"]["asks"] = [[10.002, 0.3]]
    parts = replay_all(db, s, T)
    _, rows, _ = finalize(
        s, T, {K: dict(size=1e12, price=10)}, {K: dict(low=9, high=11, close=10)}, parts
    )
    f = rows[F][0]
    assert f["qty"] == 1 and f["price"] == 10.005
    why = shortfall(o, f, dict(size=0))
    assert why == pytest.approx(dict(book_gap=50, book_depth=37, post_min=3))
    assert sum(why.values()) == pytest.approx(f["missed"])


@pytest.mark.parametrize(
    "error", ["stale_mark", "missing_mark", "early", "late", "discontinuity", "cross", "nan"]
)
def test_no_unsafe_book_or_lookahead(error):
    s = plans({K: 0.009})
    db = Observations()
    pair = db.data["probe_inputs", 0][K]
    if error == "stale_mark":
        db.data["f_marks", 0]["values"][K]["ts"] -= 60
    if error == "missing_mark":
        del db.data["f_marks", 0]
    if error == "early":
        pair["active"]["observed"] -= 1
    if error == "late":
        pair["active"]["observed"] += 501
    if error == "discontinuity":
        pair["active"]["gaps"] += 1
    if error == "cross":
        pair["arrival"]["bids"][0][0] = 11
    if error == "nan":
        pair["active"]["asks"][0][0] = float("nan")
    child = replay_window(db, s, T)[K][0]
    assert child["qty"] == 0 and child["missed"] == {"book_gap": 0.9}


def test_no_new_short_against_drifted_residual_and_exits_still_allowed():
    db = Observations((K, "B"))
    s = plans({K: -0.06})
    b = s["books"][F]
    trade(b, "B", -8, 10, 0, 0.1, 9, T - HOUR, "add")
    s["work"]["depth_cash"][F] = b["cash"]
    parts = replay_window(db, s, T)
    assert sum(r["missed"]["short_limit"] for r in parts[K]) == 6
    o = dict(s["pending"][F][0], symbol="B", side="cut", before=-8, delta=8, diff=8)
    s["pending"][F] = [o]
    for j in range(4):
        db.data["probe_inputs", j]["B"]["active"]["asks"] = [[11, 20]]
        del db.data["f_marks", j]
    cuts = replay_window(db, s, T)["B"]
    assert sum(x["qty"] for x in cuts) == 8 and all(x["px"] == 11 for x in cuts)


def test_same_instant_does_not_recycle_unseen_fill_or_later_funding():
    s = plans({K: -0.016, "B": -0.016})
    b = s["books"][F]
    old = ["J", "M", "N", "P"]
    for k in old:
        trade(b, k, -5.9, 10, 0, 0.1, 9, T - HOUR, "add")
    s["work"]["depth_cash"][F] = b["cash"]
    db = Observations([K, "B", *old])
    filled = replay_window(db, s, T)
    s["pending"][F].reverse()
    assert replay_window(db, s, T) == filled
    b["cash"] += 1000
    db.data["probe_inputs", 0][K]["active"] = None
    db.data["probe_inputs", 0]["B"]["trades"] = [[0] * 6]
    missing = replay_window(db, s, T)
    assert filled["B"][0] == missing["B"][0]
    assert filled["B"][0]["qty"] == pytest.approx(0.6)
    assert filled[K][0]["qty"] == pytest.approx(0.6)
    assert missing[K][0]["qty"] == 0
    assert sum(x["qty"] for k in [K, "B"] for x in missing[k]) <= 1.4 + 1e-8


def test_tampered_children_cannot_change_book():
    s = plans({K: 0.1})
    o = s["pending"][F][0]
    with pytest.raises(bookfill.Incomplete):
        bookfill.settle_book(s["books"][F], o, [], T, {})
    assert s["books"][F] == book()


def test_distinguish_collateral_from_short_cap():
    s = plans({K: -0.03})
    b = s["books"][F]
    trade(b, "L", 99.7, 10, 0, 0.1, 9, T - HOUR, "add")
    s["work"]["depth_cash"][F] = b["cash"]
    db = Observations([K, "L"])
    events = replay_window(db, s, T)[K]
    assert all("collateral" in x["missed"] and "short_limit" not in x["missed"] for x in events)
    assert sum(x["qty"] for x in events) == 0


def test_step_change_leaves_odd_lot_and_does_not_block_settlement():
    s = plans({K: 0.12})
    b = s["books"][F]
    trade(b, K, 10.6, 10, 0, 0.1, 9, T - HOUR, "add")
    o = dict(
        s["pending"][F][0],
        side="cut",
        before=10.6,
        delta=-10.6,
        diff=-10.6,
        step=1,
        min_qty=1,
        goal=0,
        budget=106,
    )
    bookfill.tag_order(o)
    assert o["delta"] == -10 and o["diff"] == -10.6
    s["pending"][F] = [o]
    cuts = replay_window(Observations(), s, T)[K]
    ev, why = bookfill.settle_book(b, o, cuts, T, {})
    assert why == "rounded" and ev["units"] == -10
    assert b["qty"][K] == pytest.approx(0.6)
    rest = dict(o, delta=-0.6, diff=-0.6, before=b["qty"][K])
    bookfill.tag_order(rest)
    assert rest["reason"] == "lot" and rest["delta"] == 0 and not bookfill.split(rest)


def test_read_once_shared_depth_separate_gross_caps_and_missing_marks():
    s = plans({K: 0.1})
    high, c, e = "E_long150", "C_base", "E_base"
    for name, old, qty in [(high, "L", 105), (c, "L", 105), (e, "M", 1)]:
        b = s["books"][name]
        trade(b, old, qty, 10, 0, 0.1, 9, T - HOUR, "add")
        s["work"]["depth_cash"][name] = b["cash"]
        b["cash"] += 500  # Delayed funding must not finance fills.
    obs = Observations([K, "L"])  # Only E lacks a mark for its inventory.
    reads = []
    recent = obs.recent

    def track(kind, start, end):
        reads.append(kind)
        return recent(kind, start, end)

    obs.recent = track
    results = replay_all(obs, s, T)
    assert reads == ["probe_inputs", "f_marks"]
    assert sum(x["qty"] for x in results[high][K]) == 10
    assert all(x["missed"] == {"collateral": x["size"]} for x in results[c][K])
    assert all(x["missed"] == {"book_gap": x["size"]} for x in results[e][K])
    assert results[F][K] == results[high][K]
    s["pending"] = dict(reversed(s["pending"].items()))
    assert results == replay_all(obs, s, T)


def test_partial_depth_is_not_consumed_across_accounts():
    s = plans({K: 0.1})
    obs = Observations()
    for j in range(4):
        obs.data["probe_inputs", j][K]["active"]["asks"] = [[10.002, 0.8]]
    rows = replay_all(obs, s, T)
    for name in BOOKS:
        assert sum(x["qty"] for x in rows[name][K]) == pytest.approx(3.2)
        assert all(x["missed"] == {"book_depth": 1.7} for x in rows[name][K])


def test_f_only_commit_uses_old_frozen_cash_when_present():
    s = plans({K: 0.1})
    old = s["work"]
    old["f_cash"] = old.pop("depth_cash")[F]
    for name in BOOKS:
        if name != F:
            s["pending"][name][0].pop("model")
    parts = replay_all(Observations(), s, T)
    assert set(parts) == {F}
    assert sum(row["qty"] for row in parts[F][K]) == 10


def test_six_short_targets_are_not_capped_at_f_total_for_other_books():
    weights = {str(i): -0.05 for i in range(6)}
    s = plans(weights)
    obs = Observations(weights)
    rows = replay_all(obs, s, T)
    for name in BOOKS:
        amount = sum(x["qty"] * 10 for by_symbol in rows[name].values() for x in by_symbol)
        if name == F:
            assert 240 <= amount <= 250
        else:
            assert amount == pytest.approx(300)
