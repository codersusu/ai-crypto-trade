"""Independent event-to-ledger checks, with no C++ cash/position state carried over."""

import numpy as np
import pandas as pd

from panel import CAL, OPEN, VWAP, CLOSE, VOLUME, MO, MH, ML, MC

TOL = 2e-7


def check(got, want, label, tol=TOL):
    got = np.asarray(got)
    want = np.asarray(want)
    if not np.allclose(got, want, rtol=1e-10, atol=tol):
        raise AssertionError((label, np.nanmax(np.abs(got - want))))
    return float(np.max(np.abs(got - want), initial=0))


def reconstruct(a, sig, hold, first, stop, case, d, z, check_stress=True, details=None):
    assert d.index.equals(CAL[first:stop])
    assert len(d) == stop - first
    if not len(z):
        check(d.nav, 1000, "cash account")
        return pd.DataFrame(), dict(
            records=0,
            nav_diff=0,
            orders=0,
            funding=0,
            stress_diff=0,
            same_minute=0,
            positive_ms=0,
            abs_overlap_usdt=0,
        )
    # A unique serial number is assigned to each entry. A symbol cannot have
    # more than one live lot. This groups all partial exits with their parent.
    f = z.copy()
    f["minute"] = f.minute.astype(int)
    f["row"] = f.row.astype(int)
    f["id"] = a.info[f.row.values, 1]
    f["episode"] = (
        pd.Series(np.where(f.action.eq(1), np.arange(len(f)), -1))
        .groupby(f.id)
        .cummax()
    )
    assert f.episode.ge(0).all()
    m = f.minute.to_numpy()
    r = f.row.values
    u = m % 1440
    code = f.action.to_numpy()
    assert np.all(np.diff(m) >= 0)
    delta = f.signed_qty.to_numpy()
    px = f.execution.to_numpy()
    ref = f.reference.to_numpy()
    fees = f.cost.to_numpy()
    enter = code == 1
    close = code == 2
    orders = enter | close
    settle = code == 3
    terminal = code == 4
    ids = f.episode.to_numpy()
    enterm = m[ids]
    number = np.arange(len(f))
    rem = f.groupby("episode", sort=False).signed_qty.cumsum().to_numpy()
    opened = rem - delta
    check(opened[enter], 0, "flat entry")
    check(f.groupby("episode").signed_qty.sum(), 0, "closed lots")
    same = f.groupby("id").signed_qty.cumsum().values
    check(same, rem, "single lot")
    assert np.all(a.info[r[~terminal], 0] == m[~terminal] // 1440)
    assert np.all(a.info[r, 1] == a.info[r[ids], 1])
    assert np.all((m[enter] % 15) == case.delay)
    if getattr(a, "hours", None) is not None:
        assert np.all(m[enter] < a.hours[r[enter], 0])
        assert np.all(m[~terminal] < a.hours[r[~terminal], 1])
        due = terminal & (m % 5 == 0) & (a.info[r, 0] == m // 1440)
        if due.any():
            assert np.all(m[due] == a.hours[r[due], 1])
            mark_before = a.mark[r[due], (m[due] % 1440) // 5 - 1, MC]
            if np.isfinite(mark_before).all():
                check(mark_before, px[due], "compulsory settlement proxy")
    assert np.all(m[close] >= enterm[close] + hold)
    assert np.all(delta[close] * delta[ids[close]] < 0)
    assert np.all(np.abs(rem[close]) <= np.abs(opened[close]) + 1e-8)
    # The source of a decision must be the same ID at the actual rank on that day.
    gday = m[enter] // 1440
    ranks = a.ranks[gday]
    pos = ranks == r[enter, None]
    assert np.all(pos.sum(1) == 1)
    target = sig[m[enter] // 15, pos.argmax(1)]
    check(np.sign(delta[enter]), target, "signal")
    # Price, fee and quantity are rederived from the tape, without using the
    # logged reference price. No volume from the execution minute enters sizing.
    bar = a.tape[r[orders], u[orders]]
    before = a.tape.reshape(-1, 4)[r[orders] * 1440 + u[orders] - 1]
    worst = np.where(
        delta[orders] > 0,
        np.maximum(bar[:, OPEN], bar[:, VWAP]),
        np.minimum(bar[:, OPEN], bar[:, VWAP]),
    )
    check(
        px[orders],
        bar[:, OPEN] if case.first_print else bar[:, VWAP] if case.vwap_only else worst,
        "fill price",
        1e-10,
    )
    check(ref[orders], bar[:, OPEN], "first print")
    check(fees[orders], case.bps / 10000 * np.abs(delta[orders]) * px[orders], "fee")
    grid = f.step.values
    check(
        delta[orders] / grid[orders],
        np.rint(delta[orders] / grid[orders]),
        "steps",
        2e-5,
    )
    rule = (a.static if case.static else a.rules)[r[enter]]
    check(grid[enter], rule[:, 0], "lot grid")
    previous = a.tape.reshape(-1, 4)[r[enter] * 1440 + u[enter] - 1]
    parent = f.request.values[enter]
    assert np.all(parent * previous[:, CLOSE] >= rule[:, 1] - 1e-8)
    assert np.all(
        parent * previous[:, CLOSE] <= 0.05 * f.prev_equity.values[enter] + 1e-7
    )
    assert np.all(parent <= previous[:, VOLUME] * case.participation + 1e-7)
    cap = np.minimum(before[:, VOLUME], bar[:, VOLUME]) * case.participation
    # Compare discrete units, avoiding cancellation when much of a large lot has closed.
    requested = np.where(
        enter[orders], f.request.values[orders], np.abs(opened[orders])
    )
    units = np.minimum(
        np.rint(requested / grid[orders]), np.floor(cap / grid[orders] + 1e-10)
    )
    check(np.abs(delta[orders]), units * grid[orders], "capacity")
    # Verify the full funding schedule, including absent payments. Derive
    # candidate hours from the intervals between changes in quantity.
    nxt = (
        f.groupby("episode", sort=False).minute.shift(-1).fillna(-1).astype(int).values
    )
    # A payoff is due strictly after the prior fill and up to and including
    # the next fill minute. An automatic termination at a bar boundary precedes funding.
    nxt_code = f.groupby("episode", sort=False).action.shift(-1).fillna(-1).to_numpy()
    next_record = nxt.copy()
    nxt -= ((nxt_code == 4) & (nxt >= 0) & (nxt % 5 == 0)).astype(int)
    nh = np.where(nxt >= 0, nxt // 60 - m // 60, 0)
    assert np.all(nh >= 0)
    at = np.repeat(number, nh)
    if len(at):
        intra = np.arange(len(at)) - np.repeat(np.cumsum(nh) - nh, nh)
        hour = m[at] // 60 + 1 + intra
        sr = r[at] + hour // 24 - m[at] // 1440
        actual = a.fund[sr, hour % 24, 0]
        exists = np.isfinite(actual)
        expected = np.sort(ids[at[exists]] * 1000000 + hour[exists])
    else:
        expected = np.empty(0)
    recorded = np.sort(ids[settle] * 1000000 + m[settle] // 60)
    if not np.array_equal(expected, recorded):
        raise AssertionError(
            (
                "fund schedule",
                len(expected),
                len(recorded),
                np.setxor1d(expected, recorded)[:3],
            )
        )
    rates = a.fund[r[settle], u[settle] // 60, 0]
    check(f.rate.values[settle], rates, "published rate", 1e-13)
    mark = a.mark[r[settle], u[settle] // 5, MO]
    if case.funding == 3:
        direct = a.direct[r[settle], u[settle] // 60]
        mark = np.where(direct > 0, direct, mark)
    mark = np.where(mark > 0, mark, ref[settle])
    check(px[settle], mark, "fund mark")
    flow = -opened[settle] * mark * rates
    if case.funding == 1:
        flow[:] = 0
    if case.funding == 2:
        flow = np.minimum(flow, 0)
    check(f.flow.values[settle], flow, "settlement")
    # Funding is posted before a fill in the same minute. Intraminute
    # ordering is not observable. Bound the direct effect on these fixed
    # quantities by reversing only the cash flow on the part closed.
    same_minute = settle & (next_record == m) & (nxt_code == 2)
    offsets = a.fund[r[same_minute], u[same_minute] // 60, 1]
    absolute = 0.0
    if same_minute.any():
        next_quantity = (
            f.groupby("episode", sort=False)
            .signed_qty.shift(-1)
            .to_numpy()[same_minute]
        )
        portion = -next_quantity / opened[same_minute]
        assert ((portion > 0) & (portion <= 1 + 1e-8)).all()
        absolute = np.abs(f.flow.values[same_minute] * portion).sum()
    # Synthetic cash is a bookkeeping convention for a linear future.
    # Inventory marked at each day-end completes the actual equity.
    move = -delta * px - fees + f.flow.to_numpy()
    day = m // 1440 - first
    nd = stop - first

    def sums(x):
        return np.bincount(day, weights=x, minlength=nd)

    cash = 1000 + np.cumsum(sums(move))
    check(cash, d.cash_end, "cash")
    check(sums(np.where(orders, fees, 0)), d.friction, "fees")
    check(sums(np.where(orders, np.abs(px * delta), 0)), d.turnover, "turnover")
    check(sums(np.where(orders, (px - ref) * delta, 0)), d.shortfall, "shortfall")
    check(sums(np.maximum(f.flow.values, 0)), d.receipts, "receipts")
    check(sums(np.maximum(-f.flow.values, 0)), d.payments, "payments")
    check(sums(np.where(terminal, fees, 0)), d.penalty, "penalty")
    start_nav = np.r_[1000.0, d.nav.values[:-1]]
    pnl = d.nav.values - start_nav
    factor = np.divide(
        np.log1p(pnl / start_nav), pnl, out=1 / start_nav, where=pnl != 0
    )
    contribution = move * factor[day]
    nxt = next_record
    inventory = np.zeros(nd)
    nopen = np.zeros(nd)
    for i in np.flatnonzero((nxt >= 0) & (nxt // 1440 > m // 1440)):
        for t in range(m[i] // 1440, nxt[i] // 1440):
            j = r[i] + t - m[i] // 1440
            mark = a.mark[j, -1, MC]
            if not mark > 0:
                past = a.mark[j, :, MC]
                good = past[past > 0]
                mark = good[-1] if len(good) else ref[i]
            inventory[t - first] += rem[i] * mark
            nopen[t - first] += 1
            contribution[i] += (
                rem[i] * mark * (factor[t - first] - factor[t - first + 1])
            )
    check(nopen, d.open_end, "open positions")
    diff = check(cash + inventory, d.nav, "NAV")
    check(sums(enter.astype(float)), d.opened, "entries")
    if check_stress:
        stress = stress_check(a, d, f, first, move, details=details)
    else:
        stress = np.nan
    # Attribute round-trip P&L in dollars. Ratios of positive contributions
    # use daily equity denominators, including overnight inventory.
    f["cash_move"] = move
    f["contribution"] = contribution
    f["entry_usdt"] = np.where(enter, np.abs(delta * px), 0)
    f["turnover"] = np.where(orders, np.abs(delta * px), 0)
    f["terminal"] = terminal
    f["exit_fills"] = close.astype(int)
    f["execution_loss"] = np.where(orders, (px - ref) * delta, 0)
    fills = f.groupby("episode", sort=False).agg(
        start=("minute", "first"),
        end=("minute", "last"),
        symbol_id=("id", "first"),
        qty=("signed_qty", "first"),
        entry_px=("execution", "first"),
        entry_usdt=("entry_usdt", "sum"),
        turnover=("turnover", "sum"),
        cost=("cost", "sum"),
        fund=("flow", "sum"),
        net=("cash_move", "sum"),
        log_contribution=("contribution", "sum"),
        terminal=("terminal", "max"),
        exit_fills=("exit_fills", "sum"),
        shortfall=("execution_loss", "sum"),
    )
    fills["symbol"] = a.z.symbol.values[r[fills.index.values]]
    fills["hold"] = fills.end - fills.start
    fills["net_bp"] = fills.net / fills.entry_usdt * 10000
    check(
        fills.log_contribution.sum(), np.log(d.nav.iloc[-1] / 1000), "log contributions"
    )
    check(fills.net.sum() + 1000, d.nav.iloc[-1], "roundtrip totals")
    return fills.reset_index(drop=True), dict(
        records=len(f),
        nav_diff=diff,
        orders=int(orders.sum()),
        funding=int(settle.sum()),
        stress_diff=stress,
        same_minute=int(same_minute.sum()),
        positive_ms=int(np.sum(offsets > 0)),
        abs_overlap_usdt=float(absolute),
    )


def stress_check(a, d, f, first, move, details=None):
    """Second risk calculation. Expand trades into exposed five-minute bar rows.

    The independent ledger uses actual trade intervals. The main engine
    processes all time steps, including those without an active position.
    """
    t = f.minute.to_numpy()
    start = f.loc[f.action == 1, "minute"].values // 5
    er = f.row[f.action == 1].values
    q = f.signed_qty[f.action == 1].values
    last = f.groupby("episode", sort=False).tail(1).sort_values("episode")
    stop = last.minute.values // 5
    # A terminal at the instant a bar begins does not expose that bar.
    ext = (last.action.values == 4) & (last.minute.values % 5 == 0)
    stop -= ext.astype(int)
    cnt = stop - start + 1
    idx = np.repeat(np.arange(len(cnt)), cnt)
    b = start[idx] + np.arange(len(idx)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    sr = er[idx] + b // 288 - start[idx] // 288
    lo = a.mark[sr, b % 288, ML]
    hi = a.mark[sr, b % 288, MH]
    bad = np.where(q[idx] > 0, lo, hi)
    # Reconstruct the stated trade-price proxy only where mark history is
    # unavailable. Keep the missing count in account reports.
    miss = ~(bad > 0)
    if miss.any():
        fallback = a.five[sr[miss], b[miss] % 288]
        bad[miss] = np.where(q[idx[miss]] > 0, fallback[:, 6], fallback[:, 7])
        if not np.all(bad > 0):
            raise AssertionError("missing both mark and substitute risk price")
    uniq, which = np.unique(b, return_inverse=True)
    raw = t // 5
    j = np.searchsorted(uniq, raw)
    j = np.minimum(j, len(uniq) - 1)
    delta = f.signed_qty.values
    close = f.action.eq(2).values
    # Quantity at risk is the start quantity plus any new entry in the bar.
    # Subtract earlier exit fills from later risk checks, never from their own bar.
    ix = f.index[f.action.eq(1)].to_numpy()
    ep = ix.searchsorted(f.episode.to_numpy())
    base = np.cumsum(cnt) - cnt
    dq = np.zeros(len(b))
    earlier = close & (raw < stop[ep])
    loc = base[ep[earlier]] + raw[earlier] - start[ep[earlier]] + 1
    np.add.at(dq, loc, delta[earlier])
    prior = np.cumsum(dq)
    carry = prior - np.repeat(prior[base], cnt)
    qty = q[idx] + carry
    val = qty * bad
    cash = 1000 + np.r_[0, np.cumsum(move)][np.searchsorted(raw, uniq, side="left")]
    # For bar-start terminations measure post-terminal risk.
    before_day = (f.action.values == 4) & (t % 5 == 0)

    def total(value):
        return np.bincount(which, weights=value, minlength=len(uniq))

    e = cash + total(np.where(b == start[idx], 0, val))
    order = f.action.values <= 2
    hit = base[ep[order]] + raw[order] - start[ep[order]]
    adj = np.minimum(f.flow.values, 0)
    adj[order] = (
        np.minimum(delta[order] * (bad[hit] - f.execution.values[order]), 0)
        - f.cost.values[order]
    )
    adj[before_day] = move[before_day]
    take = uniq[j] == raw
    np.add.at(e, j[take], adj[take])
    gross = total(np.abs(val))
    shorts = np.maximum(-val, 0)
    top = np.zeros(len(uniq))
    np.maximum.at(top, which, shorts)
    # Find the two largest without relying on distinct asset notionals.
    best = np.lexsort((-shorts, which))
    srt = which[best]
    sec = (
        np.r_[False, srt[1:] == srt[:-1]]
        & np.r_[True, True, srt[2:] != srt[:-2]][: len(srt)]
    )
    two = top.copy()
    two[srt[sec]] += shorts[best[sec]]
    # Independently reconstruct the previous five-minute close equity.
    prior_index = sr - (b % 288 == 0)
    prior_price = a.mark[prior_index, (b - 1) % 288, MC]
    prior_price = np.where(
        prior_price > 0, prior_price, a.tape[prior_index, ((b - 1) % 288) * 5 + 4, 2]
    )
    prev = cash + total(np.where(b == start[idx], 0, qty * prior_price))
    # Expired positions are closed just before exposure for that bar.
    # This cash move enters the risk numerator and its denominator once.
    rollover = before_day & take
    np.add.at(prev, j[rollover], move[rollover])
    assert np.isfinite(prev).all() and (prev > 0).all()
    h = e - 0.05 * gross
    diff = 0.0
    for field, x in zip(
        ["worst_margin", "worst_two", "worst_all", "worst_one"],
        [h, h - 5.25 * two, h - 2.1 * total(shorts), h - 1.05 * 11.31 * top],
    ):
        day = np.ones(len(d))
        np.minimum.at(day, uniq // 288 - first, x / prev)
        diff = max(diff, check(day, d[field].values, field))
        if details is not None:
            # One worst bar per affected UTC date. Readers can distinguish
            # overlapping restart windows from unique market events.
            for date in np.flatnonzero(day <= 0):
                inside = np.flatnonzero(uniq // 288 == first + date)
                k = inside[np.argmin((x / prev)[inside])]
                positions = np.flatnonzero(which == k)
                leading = positions[np.argmax(shorts[positions])]
                details.append(
                    dict(
                        test=field,
                        day=CAL[first + date].strftime("%Y-%m-%d"),
                        minute=int(uniq[k] % 288 * 5),
                        headroom=x[k] / prev[k],
                        reference_equity=prev[k],
                        bound_equity=e[k],
                        gross=gross[k],
                        top_short=top[k],
                        two_short=two[k],
                        all_short=shorts[positions].sum(),
                        largest_symbol=(
                            a.z.symbol.iloc[sr[leading]] if top[k] > 0 else ""
                        ),
                        short_quantity=-qty[leading] if top[k] > 0 else 0,
                        adverse_mark=bad[leading] if top[k] > 0 else np.nan,
                    )
                )
    return diff
