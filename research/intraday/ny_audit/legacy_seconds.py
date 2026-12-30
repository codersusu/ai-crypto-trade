"""Independent event-driven reconstruction of the older seconds engine.

The published entry cap is ex post 1% of the *whole second*, then limited by
the preceding minute. The step to first observed trade with no per-second
limit is attribution only. See trade_replay for causal tape participation.
"""

from dataclasses import dataclass, replace
import argparse
import numpy as np
import pandas as pd
from common import T, csv, MAJORS
from sim import Market, floor_usd
from legacy_signals import FIRST, ORIGIN, old_table
from opportunities import within
from fair import setup, orbs, momentum, span, SPANS
from old_tape import clock, read_month

STEP = 0.001


@dataclass(frozen=True)
class Spec:
    delay: int = 2
    holds: int = 4
    barriers: bool = True
    cap: bool = True
    past: bool = True
    budget: float = 0.25
    fee: float = 0.0005
    slip: float = 0.0001
    compound: bool = True


def sources(since):
    frame = clock()
    frame = frame[frame.date >= since]
    tape = {}
    for month, g in frame.groupby(frame.date.str[:7]):
        for s in MAJORS:
            array = read_month(s, month)
            for day, a in zip(g.date, array, strict=True):
                tape[s, day] = a
    return tape


def exit_order(tape, start, p, px, cfg):
    deadline = start + 3600 * cfg.holds
    assert deadline < len(tape)
    if not cfg.barriers:
        return deadline, 1, 0.0, 0.0, 0
    side = p.side
    stop = p.stop
    target = px + 1.5 * (px - stop)
    if side * (px - stop) <= 0:
        return start + 1 + cfg.delay, 7, stop, target, 0
    a = tape[start:deadline]
    hi = a[:, 1] * 0.0001
    low = a[:, 2] * 0.0001
    exists = a[:, 0] > 0
    end = ((low <= stop + 1e-9) if side == 1 else (hi >= stop - 1e-9)) & exists
    take = ((hi >= target - 1e-9) if side == 1 else (low <= target + 1e-9)) & exists
    take[0] = False
    # The published code can replace a pending target with an earlier stop
    # only if its effective due time would be strictly earlier.
    trigger = np.flatnonzero(end | take)
    if len(trigger):
        j = trigger[0]
        if start + j + 1 + cfg.delay < deadline:
            return (
                start + j + 1 + cfg.delay,
                (3 if end[j] else 4),
                stop,
                target,
                int(end[j] and take[j]),
            )
    return deadline, 1, stop, target, 0


def capacity(tick, want, cap):
    if not tick[0]:
        return 0
    if not cap:
        return want
    return min(want, int(tick[-1] * 0.01 / (tick[0] * 0.0001 * STEP)))


def play(m, tape, x, config, window, initial=1000.0, start_ready=0):
    cfg = config
    ready = start_ready
    cash = initial
    fills = []
    ledger = []
    rejections = []
    for p in x.itertuples():
        s = p.asset
        before = cash
        idx = len(ledger)
        origin = (p.t - ORIGIN) * 60
        offset = int(getattr(p, "clock", 0)) * 60
        anchor = origin - offset
        action = offset + cfg.delay
        stamp = anchor + action
        key = dict(date=p.date, asset=s, t=p.t, side=p.side)
        if origin < ready:
            rejections.append(dict(**key, reason="overlap"))
            continue
        v = m.bars[s]
        prev = v["q"][p.t - 1]
        ref = v["c"][p.t - 1]
        if not (prev > 0 and ref > 0):
            rejections.append(dict(**key, reason="stale"))
            continue
        capital = cfg.budget * (cash if cfg.compound else initial)
        budget = min(capital, prev * 0.001) if cfg.past else capital
        want = int(budget / (ref * STEP))
        if want < 1 or want * STEP * ref + 1e-10 < floor_usd(s, p.date):
            rejections.append(dict(**key, reason="too_small"))
            continue
        a = tape[s, p.date]
        if not cfg.cap:
            while action < offset + cfg.delay + 60 and not a[action, 0]:
                action += 1
            if action >= offset + cfg.delay + 60:
                rejections.append(dict(**key, reason="no_tape"))
                continue
        stamp = anchor + action
        ready = stamp + 1
        lots = capacity(a[action], want, cfg.cap)
        if not lots:
            rejections.append(
                dict(**key, reason="no_capacity" if a[action, 0] else "no_tape")
            )
            continue
        side = int(p.side)
        raw = a[action, 0] * 0.0001
        price = raw * (1 + side * cfg.slip)
        fee = price * lots * STEP * cfg.fee
        cost = (price - raw) * side * lots * STEP
        cash -= fee
        fills.append(
            dict(
                **key,
                trade=idx,
                second=stamp,
                lots=side * lots,
                price=price,
                why=0,
                request=stamp,
                commission=fee,
                flow=-fee,
                cash=cash,
            )
        )
        due, reason, stop, target, conflict = exit_order(a, action, p, price, cfg)
        live = lots
        paid = received = realized = gross = average = parts = settles = 0
        start = action
        f = m.fund[s]
        end = due
        while live:
            assert end < len(a), (p.date, s, end)
            units = capacity(a[end], live, cfg.cap)
            if not units:
                end += 1
                continue
            j, k = np.searchsorted(
                f["ms"],
                [
                    FIRST + (anchor + start) * 1000 + 999,
                    FIRST + (anchor + end) * 1000 + 999,
                ],
                side="right",
            )
            for h in range(j, k):
                tax = live * STEP * side * f["rate"][h] * f["price"][h]
                paid += max(0, tax)
                received -= min(0, tax)
                cash -= tax
                settles += 1
            exit_raw = a[end, 0] * 0.0001
            value = exit_raw * (1 - side * cfg.slip)
            charge = units * STEP * value * cfg.fee
            gain = side * units * STEP * (value - price)
            cash += gain - charge
            fee += charge
            cost += side * units * STEP * (exit_raw - value)
            gross += side * units * STEP * (exit_raw - raw)
            realized += gain
            average += units * value / lots
            fills.append(
                dict(
                    **key,
                    trade=idx,
                    second=anchor + end,
                    lots=-side * units,
                    price=value,
                    why=reason,
                    request=anchor + due,
                    commission=charge,
                    flow=gain - charge,
                    cash=cash,
                )
            )
            live -= units
            parts += 1
            start = end
            end += 1
        ready = anchor + end
        net = cash - before
        assert abs(net - gross + cost + fee + paid - received) < 1e-8
        ledger.append(
            dict(
                **key,
                order=idx,
                minute=p.t - ORIGIN,
                entry=stamp,
                exit=ready - 1,
                want=want,
                lots=lots,
                entry_px=price,
                exit_px=average,
                stop=stop,
                target=target,
                before=before,
                after=cash,
                gross=gross,
                cost=cost,
                fee=fee,
                paid=paid,
                received=received,
                settlements=settles,
                reason=reason,
                close_request=anchor + due,
                parts=parts,
                exit_wait=end - due - 1,
                conflict=conflict,
                net=net,
            )
        )
    account = pd.DataFrame(ledger)
    failures = pd.DataFrame(
        rejections, columns=["date", "asset", "t", "side", "reason"]
    )
    detail = pd.DataFrame(fills)
    a, b = window
    days = (pd.Timestamp(b) - pd.Timestamp(a)).days
    nav = np.r_[initial, account.after]
    summary = dict(
        start=a,
        stop=b,
        signals=len(x),
        trades=len(account),
        rejects=len(failures),
        **{
            k: int((failures.reason == k).sum())
            for k in ("overlap", "stale", "too_small", "no_tape", "no_capacity")
        },
        partial=int((account.want != account.lots).sum()),
        exit_wait=int(account.exit_wait.sum()),
        fills=len(detail),
        final=cash,
        net=cash - initial,
        cagr=(cash / initial) ** (365 / days) - 1,
        win=(account.net > 0).mean(),
        dd=(1 - nav / np.maximum.accumulate(nav)).max(),
        gross=account.gross.sum(),
        fee=account.fee.sum(),
        cost=account.cost.sum(),
        funding=account.received.sum() - account.paid.sum(),
    )
    return summary, account, detail, failures


def compare(new, old, s, part):
    assert len(new) == len(old), (s, part, len(new), len(old))
    cols = [k for k in old if k in new]
    differences = []
    for name in cols:
        error = new[name].values - old[name].values
        absolute = np.abs(error)
        if (
            name
            in "order trade minute side entry exit want lots settlements reason close_request parts exit_wait conflict second why request".split()
        ):
            assert not absolute.any(), (
                s,
                part,
                name,
                new.iloc[absolute.argmax()].to_dict(),
                old.iloc[absolute.argmax()].to_dict(),
            )
        else:
            assert absolute.max() < 1e-5, (s, part, name, absolute.max())
        differences.append(
            dict(asset=s, part=part, field=name, n=len(old), max_error=absolute.max())
        )
    return differences


def repeat(m, tape, o, since):
    results = []
    errors = []
    ledgers = []
    executions = []
    rejects = []
    for s in MAJORS:
        a = o[(o.asset == s) & o.xnys & (o.side == 1)]
        tickets = old_table(s, "tickets")
        fills = old_table(s, "fills")
        cases = old_table(s, "performance")
        cases = cases.loc[cases.scenario == "standard"]
        for item in cases.itertuples():
            if item.start < since:
                continue
            window = item.start, item.stop
            d = a[within(a, window)]
            summary, book, actions, declined = play(m, tape, d, Spec(), window)
            print(s, item.period, len(book), summary["final"], item.final, flush=True)
            diff = abs(summary["final"] - item.final)
            assert diff < 1e-6 and len(book) == item.trades
            for field in (
                "signals",
                "overlap",
                "stale",
                "too_small",
                "no_tape",
                "no_capacity",
                "partial",
                "exit_wait",
            ):
                assert summary[field] == getattr(item, field), (s, item.period, field)
            results.append(
                dict(
                    asset=s,
                    period=item.period,
                    expected=item.final,
                    error=diff,
                    **summary,
                )
            )
            if item.period == "whole":
                ledgers.append(book)
                executions.append(actions)
                rejects.append(declined)
                errors.extend(compare(book, tickets, s, "tickets"))
                errors.extend(compare(actions, fills, s, "fills"))
        if since > "2021-01-01":
            # Smoke check when source archives are still being verified
            cut = (pd.Timestamp(since) - pd.Timestamp("2021-01-01")).days * 86400
            history = tickets[tickets.entry >= cut]
            offset = history.order.iloc[0]
            control = fills[fills.trade >= offset].copy()
            control["trade"] -= offset
            xx = a[a.date >= since]
            _, book, actions, _ = play(
                m, tape, xx, Spec(), (since, "2026-12-01"), history.before.iloc[0]
            )
            errors.extend(compare(book, history.drop(columns="order"), s, "tickets"))
            errors.extend(compare(actions, control, s, "fills"))
            print(s, since, len(book), len(actions), book.after.iloc[-1], flush=True)
    if since == "2021-01-01":
        csv(results, "legacy_restarts.csv")
        csv(errors, "legacy_errors.csv")
        for group, name in [
            (ledgers, "trades"),
            (executions, "fills"),
            (rejects, "rejects"),
        ]:
            csv(pd.concat(group, ignore_index=True), "legacy_" + name + ".csv.gz")


def connect(m, tape, z, o):
    first = orbs(o)
    combo = orbs(o, True, True, True, "same")
    new = momentum(z)
    cfg = Spec()
    time = replace(cfg, barriers=False)
    minute = replace(time, delay=60)
    free = replace(minute, cap=False)
    normal = replace(free, past=False)
    both = replace(normal, slip=0.0003, budget=0.60)
    results = []
    stage = [
        ("00_any", o[o.xnys & (o.side == 1)], cfg),
        ("01_first", first, cfg),
        ("02_no_barrier", first, time),
        ("03_sixty", first, minute),
        ("04_no_second_cap", first, free),
        ("05_no_previous_cap", first, normal),
    ]
    for name, d in [("ORB", combo), ("MOM", new), ("M2", new[new.accept == True])]:  # noqa: E712
        for hold in [4, 8]:
            for delay in [2, 60]:
                for cap in [True, False]:
                    stage.append(
                        (
                            f"{name}_{hold}h_{delay}s_{int(cap)}",
                            d,
                            replace(both, delay=delay, holds=hold, cap=cap),
                        )
                    )
    for period in SPANS:
        base = span(period)
        previous = 0
        for name, d, c in stage:
            if name.startswith("M2") and period not in (
                "test",
                "test_early",
                "late",
                "published",
            ):
                continue
            sample = d[within(d, base)]
            a, *_ = play(m, tape, sample, c, base)
            change = a["net"] - previous if name[0].isdigit() else np.nan
            previous = a["net"]
            results.append(dict(period=period, stage=name, increment=change, **a))
        tab = pd.read_csv(T / "ladder.csv")
        source = tab[(tab.period == period) & (tab.name == "02_time4")].iloc[0]
        anchor = next(
            item["net"]
            for item in results
            if item["period"] == period and item["stage"] == "05_no_previous_cap"
        )
        results.append(
            dict(
                period=period,
                stage="06_minute_matching",
                increment=source.net - anchor,
                net=source.net,
                final=source.ending,
                start=source.start,
                stop=source.stop,
                trades=source.trades,
                win=source.win,
                fee=source.commission,
                cost=source.friction,
                dd=source.dd,
                cagr=source.cagr,
                partial=source.partial,
                funding=source.funding,
                gross=source.gross,
            )
        )
    csv(results, "seconds_bridge.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--since", default="2021-01-01")
    since = parser.parse_args().since
    assert since.endswith("-01")
    m = Market("archive", want_mark=False, want_spot=False)
    z, o = setup(m)
    tape = sources(since)
    repeat(m, tape, o, since)
    if since == "2021-01-01":
        connect(m, tape, z, o)


if __name__ == "__main__":
    main()
