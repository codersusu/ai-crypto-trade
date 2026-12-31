"""Reconstruct the VWAP branch without trusting its opening or final balance."""

from contextlib import nullcontext
from copy import deepcopy
from unittest.mock import Mock

import pytest

from paper import BOOKS, DAY, HOUR
from paper.db import Store
from paper.ledger import Incomplete, book, funding, trade

START = 10 * DAY
NAME = "C_base"
K = "XYZUSDT"


@pytest.fixture
def pair():
    main = {name: book() for name in BOOKS}
    first = trade(main[NAME], K, 10, 5, 0.02, 1, 123, START - HOUR, "add")
    shadow = deepcopy(main)
    morning = funding(main[NAME], K, 0.01, 5, START)
    assert morning == funding(shadow[NAME], K, 0.01, 5, START)
    full = trade(main[NAME], K, -10, 7, 0.05, 1, 123, START + HOUR, "cut")
    partial = trade(shadow[NAME], K, -7, 6, 0.10, 1, 123, START + HOUR, "cut")
    late = funding(shadow[NAME], K, -0.02, 6, START + 2 * HOUR)
    primary = [(i, NAME, e["ts"], e["kind"], K, e) for i, e in enumerate([first, morning, full], 1)]
    rows = [
        (START, "", [[NAME, morning]]),
        (START + HOUR, "", []),
        (START + 2 * HOUR, "", [[NAME, partial]]),
        (START + 3 * HOUR, "", [[NAME, late]]),
    ]
    state = dict(
        start=START - DAY,
        last_ts=START + 3 * HOUR,
        books=main,
        shadow=dict(start=START, books=shadow),
    )

    def cursor(name):
        data = {"restore": primary, "restore_shadow": rows}[name]
        cur = Mock()
        cur.__iter__ = lambda self: iter(data)
        return nullcontext(cur)

    conn = Mock()
    conn.cursor.side_effect = cursor
    conn.transaction.side_effect = nullcontext
    conn.execute.return_value.fetchone.return_value = (len(primary),)
    return Store(conn, "pair-test"), rows, state


def test_replay_common_opening_then_different_fills_and_late_funding(pair):
    db, rows, state = pair
    saved = deepcopy(state)
    assert db.verify(state) == db.verify(state) == 3
    assert state == saved
    # The same correction across two slots is still a duplicate, even if
    # the checkpoint happens to include the double credit as well.
    duplicate = deepcopy(rows[0][2][0])
    rows[1][2].append(duplicate)
    funding(state["shadow"]["books"][NAME], K, 0.01, 5, START)
    with pytest.raises(Incomplete, match="Invalid shadow event"):
        db.verify(state)


@pytest.mark.parametrize(
    "change",
    [
        lambda rows, state: rows.pop(1),  # even empty slots are mandatory
        lambda rows, state: rows.pop(),
        lambda rows, state: rows.insert(1, rows[0]),
        lambda rows, state: rows.append((START + 4 * HOUR, "", [])),
        lambda rows, state: rows[2][2][0][1].update(ts=START - HOUR),
        lambda rows, state: rows[2][2][0][1].update(units=-5),
        lambda rows, state: rows[2][2][0][1].pop("symbol"),
        lambda rows, state: rows[3][2][0].pop(),
        lambda rows, state: state["shadow"]["books"][NAME].update(cash=2000),
        lambda rows, state: state["shadow"]["books"].pop("CF_guard"),
        lambda rows, state: state["shadow"].update(start=START + HOUR),
        lambda rows, state: state.pop("shadow"),
    ],
)
def test_incomplete_or_corrupt_shadow_cannot_pass_verification(pair, change):
    db, rows, state = pair
    change(rows, state)
    with pytest.raises(Incomplete):
        db.verify(state)


def test_pair_drawdowns_use_hourly_highs_and_fork_value_not_lifetime_peak():
    from paper import bookfill, pairing
    from paper.engine import initial

    t = bookfill.START
    state = initial(t)
    state["closed"] = {K: 10.0}
    b = state["books"][NAME]
    trade(b, K, 10.0, 5, 0, 0.1, 123, t - HOUR, "add")
    b["peak"] = 1300
    z = pairing.fork(state, t)
    first = pairing.mark(state, t, {}, {})["cards"][NAME]
    assert first["base"] == 1050 and first["primary"]["dd"] == 0
    trade(z["books"][NAME], K, -10.0, 10, 0, 0.1, 123, t + HOUR, "cut")
    for step, price in enumerate([20, 8, 24], 1):
        state["closed"][K] = price
        data = pairing.mark(state, t + step * HOUR, {}, {})
    card = data["cards"][NAME]
    assert card["primary"]["mdd"] == pytest.approx(1030 / 1150 - 1)
    assert card["primary"]["ret"] == pytest.approx(1190 / 1050 - 1)
    assert card["primary"]["dd"] == card["shadow"]["mdd"] == 0
    assert len(data["history"]) == 2 and data["history"][-1]["ts"] == t + 3 * HOUR
    with pytest.raises(Incomplete, match="Non-contiguous"):
        pairing.mark(state, t + 3 * HOUR, {}, {})
