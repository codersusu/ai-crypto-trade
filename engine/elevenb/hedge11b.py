"""Round 11B. Transfer R7's paired carry rules to the R11 contemporaneous pools.

Use the published schedule for replay (default). --verify only needs the result tables.
The account buys spot and shorts the same units on the perpetual. Orders use
daily opens. A short-window capacity check has no effect on fills or selection.
Spot cannot serve as collateral. Neither cross-market atomicity nor actual
live margin/fees can be inferred from these data.
"""
import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from math import floor, gcd, lcm, sqrt
from pathlib import Path
import sys
import os

sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine/eleven'))
from base11 import Day, Signals, CAP, history, lag, read, put, sha, ymd

OUT = ROOT / 'results/round11b'
CACHE = ROOT / 'cache/round7'
DATA = ROOT / 'research/data7/inputs'
HOURS = [CACHE / 'tape_spot.csv', CACHE / 'session_spot.csv',
         DATA / 'hours_spot.csv.gz', DATA / 'add_hours_spot.csv.gz']
INPUTS = [ROOT / 'research/data11/inputs/calendar.npz', CACHE / 'spot.csv',
          ROOT / 'inputs/spot/bn_symbols.csv', DATA / 'rules.csv',
          DATA / 'unicode_spot_klines.csv.gz', *HOURS]
UNITS = {'1000SHIB', '1000XEC', '1000LUNC', '1000PEPE', '1000BONK', '1000FLOKI'}
RULES = dict(positive=0., cover_cost=2 * (.0018 + .0012) / 7)
POOLS = ('front', 'outside', 'thin')
TESTS = ('base', 'half', 'none', 'joint')
FIXED = ('hedge_inputs.csv', 'hedge_coverage.csv', 'hedge_targets.csv.gz')
RESULTS = ('hedge.csv', 'hedge_trades.csv.gz')
DAY = 86400000
EPS = 1e-7


def source(p):
    """Some offline packages store the uncompressed R7 cache files as .csv.gz."""
    if p.parent == CACHE and not p.exists():
        return p.with_suffix('.csv.gz')
    return p


def describe(p):
    if source(p) == p:
        size, digest = p.stat().st_size, sha(p)
    else:
        size, h = 0, sha256()
        with gzip.open(source(p), 'rb') as f:
            while data := f.read(1024*1024):
                size += len(data)
                h.update(data)
        digest = h.hexdigest()
    return dict(file=str(p.relative_to(ROOT)), size=size, sha256=digest)


def common_step(spot, perp, unit):
    a, b = Fraction(str(spot)) / int(unit), Fraction(str(perp))
    return float(Fraction(lcm(a.numerator, b.numerator), gcd(a.denominator, b.denominator)))


def clock(m, d):
    delta = d.time.to_numpy() // DAY - m.date[0].value // (DAY * 10**6)
    assert (d.time % DAY == 0).all() and min(delta) >= 0 and max(delta) < m.t
    return delta


class Spot:
    def __init__(self, m):
        fields = ['symbol', 'time', 'o', 'c', 'quote']
        d = read(source(INPUTS[1]), usecols=fields + ['restored'])
        spec = ['minimum', 'step', 'max_market_qty']
        rules = read(INPUTS[2]).query("pool == 'include'").set_index('symbol')[spec]
        older = set(d.loc[d.restored == 1, 'symbol'])
        assert older == {'NBT'} and not older.intersection(set(rules.index))
        rules.loc['NBT'] = [5., .001, 1e8]
        extra = read(INPUTS[4], usecols=fields)
        other = read(INPUTS[3]).query("side == 'spot'").set_index('symbol')[spec]
        rules = pd.concat([rules, other.loc[sorted(extra.symbol.unique())]]).sort_index()
        self.names = rules.index
        self.rules = rules.to_numpy(dtype='d', copy=True)
        self.rules[self.rules[:, 2] <= 0, 2] = 1e18
        assert self.names.is_unique and np.isfinite(self.rules).all() and (self.rules[:, 1] > 0).all()
        d = pd.concat([d[fields], extra], ignore_index=True)
        assert not d.duplicated(['time', 'symbol']).any()
        i, j = clock(m, d), self.names.get_indexer(d.symbol)
        assert j.min() >= 0 and (d[['o', 'c', 'quote']] > 0).all().all()

        def matrix(field):
            v = np.full((m.t, len(self.names)), np.nan)
            v[i, j] = d[field].to_numpy()
            return v

        self.op, self.close, quote = (matrix(k) for k in ('o', 'c', 'quote'))
        self.adv = np.nan_to_num(lag(np.minimum(quote, history(quote, 30, 'median', 15))))
        self.liquid = ((history(np.isfinite(self.close), 90, 'sum') == 90)
                       & (history(quote, 30, 'median') >= 2e6) & (quote >= 5e5))
        self.u = np.array([1000 if k in UNITS else 1 for k in m.roots], dtype='i8')
        self.ids = self.names.get_indexer([k[4:] if k in UNITS else k for k in m.roots])
        self.lot = np.array([common_step(self.rules[s, 1], m.rule[k, 1], self.u[k]) if s >= 0 else np.nan
                             for k, s in enumerate(self.ids)])

    def add_hours(self, m):
        columns = ['symbol', 'time', 'slots', 'v0', 'v1', 'v2', 'px1', 'px2']
        raw = pd.concat([read(source(path), usecols=columns) for path in HOURS], ignore_index=True)
        d = raw.drop_duplicates(['symbol', 'time'])
        d = d[d.symbol.isin(self.names)]
        i, j = clock(m, d), self.names.get_indexer(d.symbol)
        self.tape = np.zeros((*self.op.shape, 4))
        self.tape[:, :, ::2] = -1
        for h in (1, 2):
            mask = 3 << (h - 1)
            exists = (d.slots.to_numpy(dtype='i') & mask) == mask
            vol = np.minimum(d[f'v{h-1}'], d[f'v{h}'])
            self.tape[i, j, 2*h-2] = np.where(exists, d[f'px{h}'], -1.)
            self.tape[i, j, 2*h-1] = np.where(exists, vol, 0.)
        assert np.isfinite(self.tape).all()


def candidates(m, spot):
    # Same R7 daily funding attribution and stable tie-break, ordered by R11 ID.
    e = m.pay
    daily = np.bincount(e.day.astype('i8') * m.n + e.asset, weights=e.rate,
                        minlength=m.t*m.n).reshape(m.shape)
    daily[~m.paid] = np.nan
    rates = history(daily, 7, 'mean')
    tiers = Signals(m).tiers
    matched = (spot.ids >= 0) & np.isfinite(spot.close[:, spot.ids])
    liquid = matched & spot.liquid[:, spot.ids]
    valid = liquid & (np.abs(m.close / (spot.close[:, spot.ids] * spot.u) - 1.) <= .10)
    dates = np.arange(m.start - 2, m.t - 2)
    monday = dates[m.date[dates].weekday == 0]
    assert set(monday) == set(t for t in range(m.start-3, m.t-3) if m.date[t].weekday() == 0)
    targets, rows, coverage = {}, [], []
    for tier in POOLS:
        in_pool = tiers[tier]
        allowed = in_pool & valid
        assert np.isfinite(rates[allowed]).all()
        for rule, threshold in RULES.items():
            pos = allowed & (rates > threshold)
            schedule = {}
            for i in monday:
                ids = np.flatnonzero(pos[i])
                chosen = sorted(ids, key=lambda j: -rates[i, j])[:4]
                assert len(set(spot.ids[chosen])) == len(chosen)
                schedule[i] = chosen
                for rank, j in enumerate(chosen, start=1):
                    # Independent check of signal dates and applied unit multiplier.
                    assert abs(rates[i, j] - sum(daily[i-6:i+1, j])/7) < 1e-12
                    rows.append(dict(tier=tier, rule=rule, signal=ymd(m.date[i]), rank=rank,
                                     symbol=m.symbols[j], spot=spot.names[spot.ids[j]], unit=spot.u[j],
                                     rate7=rates[i, j], threshold=threshold))
            targets[tier, rule] = schedule
            for period in ('whole', 'late'):
                start, end = m.span(period)
                days = monday[(monday >= start-2) & (monday <= end-2)]
                coverage.append(dict(tier=tier, rule=rule, period=period, mondays=len(days),
                    universe=in_pool[days].sum(), same_spot=(in_pool[days] & matched[days]).sum(),
                    liquid=(in_pool[days] & liquid[days]).sum(), aligned=allowed[days].sum(),
                    clears=pos[days].sum(), active_weeks=sum(bool(schedule[d]) for d in days),
                    full_weeks=sum(len(schedule[d]) == 4 for d in days),
                    selected=sum(len(schedule[d]) for d in days),
                    distinct=len({j for d in days for j in schedule[d]}),
                    restored=sum(m.symbols[j].endswith('@') for d in days for j in schedule[d])))
    return targets, pd.DataFrame(coverage), pd.DataFrame(rows)


def prepare(freeze):
    m = Day()
    s = Spot(m)
    targets, coverage, rows = candidates(m, s)
    inputs = pd.DataFrame([describe(p) for p in INPUTS])
    for name, data in zip(FIXED, [inputs, coverage, rows]):
        if freeze:
            put(name, data, OUT)
        else:
            pd.testing.assert_frame_equal(data, read(OUT/name), check_exact=True, check_dtype=False)
    return m, s, targets


def settlements(m):
    """00 UTC belongs to the old book. Later settlements belong to the new book."""
    e = m.pay
    cell = e.day.astype('i8') * m.n + e.asset
    values = e.rate * e.settle

    def aggregate(x):
        return np.bincount(cell, weights=x, minlength=m.t*m.n).reshape(m.shape)

    m.ceiling = np.maximum(m.high, m.mark)
    np.maximum.at(m.ceiling.ravel(), cell, e.settle)
    m.entries = []
    for group in [e.hour == 0, e.hour != 0]:
        v = values * group
        m.entries.append((aggregate(np.maximum(v, 0)), aggregate(np.minimum(v, 0)),
                          aggregate((e.estimate > 0) * group), aggregate(group)))
    np.testing.assert_allclose(sum(a+b for a, b, _, _ in m.entries), m.funding, atol=1e-10)


def capacity(m, s, i, j, q, entry):
    # Independent adjacent-hour volumes in base units. This audit never changes orders.
    k, u = s.ids[j], s.u[j]
    h = 2 if entry else 0
    p, v = s.tape[i, k, h:h+2]
    x, w = m.tape[m.addr[i, j], h:h+2]
    if p < 0 or x < 0:
        return 'missing'
    if min(p, x) <= 0 or q*u > .0001*v + 1e-12 or q > .0001*w + 1e-12:
        return 'shortfall'
    if q*u*p < max(5, s.rules[k, 0])-EPS or (entry and q*x < max(5, m.rule[j, 0])-EPS):
        return 'minimum'
    return 'fits'


def replay(m, s, plan, tier, rule, period, first, last, test, tape=None):
    mult, delay = (2., 3) if test == 'joint' else (1., 2)
    income = {'none': 0., 'half': .5}.get(test, 1.)
    expense = float(test != 'none')
    tag = dict(tier=tier, rule=rule, period=period, test=test)
    cash = prev = CAP
    active, pending = {}, set()
    fees = funding = basis = turn = short_total = 0.
    opened = closed = forced = deferred = blocked = skipped = estimates = events = 0
    shock = pair = all_shorts = tail = breach = breach10 = exposed = over = 0
    room = room10 = 1.
    gross_peak = post_order_peak = 0.
    nav = [CAP]
    windows = dict(fits=0, missing=0, shortfall=0, minimum=0)
    zero_spot = absent_perp = 0
    # Positive credits are not relied on for the day's margin tests.
    credits = 0.

    def payment(i, j, entry, group):
        nonlocal funding, cash, credits, estimates, events
        pos, neg, fallback, count = m.entries[group]
        q = entry['qty']
        c = q*pos[i, j]*income
        f = c + q*neg[i, j]*expense
        cash += f
        funding += f
        entry['funding'] += f
        credits += c
        estimates += int(fallback[i, j])
        events += int(count[i, j])

    def charges(z, rate, vol):
        return mult*z*rate*(1. + min(1., 45.*sqrt(z/max(1., vol))))

    def costs(i, j, a, b):
        return charges(a, .0018, s.adv[i, s.ids[j]]) + charges(b, .0012, m.adv[i, j])

    def priced(i, j, q, opening=True):
        k, u = s.ids[j], s.u[j]
        if opening:
            return q*u*s.op[i, k], q*m.open[i, j]
        return q*u*s.close[i, k], q*m.mark[i, j]

    def log(i, j, a, b, fee, reason, window):
        nonlocal basis
        hold = active[j]
        diff = (a - hold['spot_in']) - (b - hold['short_in'])
        basis += diff
        if tape is not None:
            tape.append(dict(**tag, symbol=m.symbols[j], **hold, end=ymd(m.date[i]), reason=reason,
                             spot_out=a, short_out=b, close_fee=fee, exit_window=window,
                             price_pnl=diff, pnl=diff + hold['funding'] - hold['open_fee'] - fee))

    def risk(values):
        nonlocal room, room10, shock, pair, all_shorts, tail, breach, breach10
        if not values:
            return
        v = sorted(values, reverse=True)
        total = sum(v)
        one, two = v[0], sum(v[:2])
        slack = cash - credits - 1.05*total
        room = min(room, slack/prev)
        room10 = min(room10, (slack - .05*total)/prev)
        breach |= int(slack <= 0)
        breach10 |= int(slack <= .05*total)
        shock |= int(slack <= 5.*1.05*one)
        pair |= int(slack <= 5.*1.05*two)
        all_shorts |= int(slack <= 2.*1.05*total)
        tail |= int(slack <= 11.31*1.05*one)

    for i in range(first, last+1):
        signal = i - delay
        wants = plan.get(signal)
        if wants is not None:
            pending = set(active).difference(wants)
        credits = 0.
        for j, entry in active.items():
            payment(i, j, entry, 0)
        # A first guard before 00 fills also checks contracts about to be sold.
        risk([entry['qty']*(m.open[i, j] if m.valid[i, j] else m.mark[i-1, j])
              for j, entry in active.items()])
        for j in list(active):
            k, u, q = s.ids[j], s.u[j], active[j]['qty']
            a, b = priced(i, j, q)
            if not np.isfinite(a+b):
                # R7 disappearance convention. Sell a missing spot for zero.
                # A missing short settles at prior mark plus a 5% penalty.
                zero_spot += int(not np.isfinite(a))
                absent_perp += int(not np.isfinite(b))
                a = a if np.isfinite(a) else 0.
                fee = charges(a, .0018, s.adv[i, k])
                if np.isfinite(b):
                    fee += charges(b, .0012, m.adv[i, j])
                else:
                    b = q*m.mark[i-1, j]
                    fee += .05*b
                reason, window = 'forced', 'forced'
                forced += 1
            elif j not in pending:
                continue
            elif (a < max(5., s.rules[k, 0])-EPS or q*u > s.rules[k, 2]+EPS or q > m.rule[j, 2]+EPS
                  or a > .0002*s.adv[i, k]+EPS or b > .0002*m.adv[i, j]+EPS):
                deferred += 1
                continue
            else:
                fee = costs(i, j, a, b)
                window = capacity(m, s, i, j, q, False)
                windows[window] += 1
                reason = 'normal'
                closed += 1
                turn += a+b
            cash += a-b-fee
            fees += fee
            log(i, j, a, b, fee, reason, window)
            active.pop(j)
            pending.discard(j)

        if wants is not None:
            legs = [priced(i, j, entry['qty']) for j, entry in active.items()]
            budget = cash + sum(a-b for a, b in legs)
            gross = sum(a+b for a, b in legs)
            available = budget - gross
            for j in wants:
                if j in active:
                    continue
                k, u = s.ids[j], s.u[j]
                sp, pp = priced(i, j, 1.)
                if (len(active) >= 4 or not np.isfinite(sp+pp) or min(sp, pp) <= 0
                        or not (s.adv[i, k] > 0 and m.adv[i, j] > 0)):
                    blocked += 1
                    continue
                qmax = min(.06*budget/max(sp, pp), s.rules[k, 2]/u, m.rule[j, 2],
                           .0002*s.adv[i, k]/sp, .0002*m.adv[i, j]/pp,
                           max(0., available)/(sp+pp)/(1.+.0036*mult))
                q = floor(qmax/s.lot[j] + 1e-8)*s.lot[j]
                a, b = q*sp, q*pp
                if a < max(5., s.rules[k, 0])-EPS or b < max(5., m.rule[j, 0])-EPS:
                    skipped += 1
                    continue
                for n in (q*u/s.rules[k, 1], q/m.rule[j, 1]):
                    assert abs(n - round(n)) < 1e-4
                fee = costs(i, j, a, b)
                available -= a+b+fee
                gross += a+b
                assert max(a, b) <= .06*budget + EPS and available >= -EPS
                post_order_peak = max(post_order_peak, gross/(gross+available))
                window = capacity(m, s, i, j, q, True)
                windows[window] += 1
                fees += fee
                cash += b-a-fee
                opened += 1
                turn += a+b
                active[j] = dict(start=ymd(m.date[i]), qty=q, unit=u, spot_in=a, short_in=b,
                                 open_fee=fee, funding=0., entry_window=window)
        spot_value = short_value = 0.
        for j, entry in active.items():
            payment(i, j, entry, 1)
            a, b = priced(i, j, entry['qty'], False)
            spot_value += a
            short_value += b
        risk([entry['qty']*m.ceiling[i, j] for j, entry in active.items()])
        equity = cash + spot_value - short_value
        assert np.isfinite(equity)
        if breach or equity <= 0:
            breach = 1
            nav.extend([0.]*(last-i+1))
            break
        if active:
            exposed += 1
        gross_peak = max(gross_peak, (spot_value + short_value)/equity)
        over += int(spot_value + short_value > equity + EPS)
        short_total += short_value/equity
        nav.append(equity)
        prev = equity

    days = last-first+1
    assert len(nav) == days+1
    fee_est = 0.
    if not breach:
        for j, entry in active.items():
            a, b = priced(last, j, entry['qty'], False)
            fee_est += costs(last, j, a, b)
            log(last, j, a, b, 0., 'marked', 'marked')
        assert abs(nav[-1]-CAP-basis-funding+fees) < 1e-6
    return dict(**tag, first=ymd(m.date[first]), last=ymd(m.date[last]), days=days, cap=CAP,
                final=nav[-1], cagr=(nav[-1]/CAP)**(365./days)-1,
                dd=np.max(1.-nav/np.maximum.accumulate(nav)), basis=basis if not breach else np.nan,
                net_funding=funding, fees=fees, turnover=turn, unwind_estimate=fee_est,
                opened=opened, closed=closed, forced=forced, zero_spot=zero_spot, absent_perp=absent_perp,
                deferred=deferred, blocked=blocked, skipped=skipped, ending_pairs=len(active),
                **windows, fallback=estimates, settlements=events, active_days=exposed,
                avg_short=short_total/days, post_entry_peak=post_order_peak, gross_peak=gross_peak,
                over_days=over, min_room=room, min_room10=room10,
                hit500=shock, hit_pair=pair, hit_all=all_shorts, hit1131=tail,
                breach5=breach, breach10=breach10)


def verify():
    """Check result arithmetic and every held symbol against the frozen Monday list."""
    cov, targets, summary, trades = [read(OUT/k) for k in (*FIXED[1:], *RESULTS)]
    assert len(read(OUT/FIXED[0])) == len(INPUTS)
    assert set(summary.tier) == set(POOLS) and set(summary.rule) == set(RULES)
    assert not targets.duplicated(['tier', 'rule', 'signal', 'symbol']).any()
    assert pd.to_datetime(targets.signal).dt.weekday.eq(0).all()
    assert (targets.rate7 > targets.rule.map(RULES)).all() and targets['rank'].between(1, 4).all()
    assert (summary.opened == summary.closed + summary.forced + summary.ending_pairs).all()
    assert (summary.opened + summary.closed == summary[['fits', 'missing', 'shortfall', 'minimum']].sum(axis=1)).all()
    assert summary.cap.eq(1000).all() and (summary.post_entry_peak <= 1.+EPS).all()
    valid = summary[summary.breach5 == 0]
    np.testing.assert_allclose(valid.final-CAP, valid.basis + valid.net_funding - valid.fees, atol=1e-6)
    np.testing.assert_allclose(summary.cagr, (summary.final/CAP)**(365./summary.days)-1, atol=1e-12)
    target_index = set(map(tuple, targets[['tier', 'rule', 'signal', 'symbol']].to_numpy()))
    for t in trades.itertuples():
        signal = ymd(pd.Timestamp(t.start) - pd.Timedelta(days=2))
        assert (t.tier, t.rule, signal, t.symbol) in target_index
        pnl = t.spot_out - t.spot_in - t.short_out + t.short_in + t.funding - t.open_fee - t.close_fee
        assert abs(pnl-t.pnl) < EPS
    for (tier, rule), group in summary.groupby(['tier', 'rule']):
        assert len(group) == 49 + len(TESTS)*2
        restarts = group[group.period == 'restart']
        assert len(restarts) == restarts['first'].nunique() == 49 and restarts.days.eq(720).all()
        for period in ('whole', 'late'):
            rows = group[group.period == period]
            assert set(rows.test) == set(TESTS)
            subset = trades[(trades.tier == tier) & (trades.rule == rule) & (trades.period == period)]
            result = rows[rows.test == 'base'].iloc[0]
            assert len(subset) == result.opened and abs(subset.pnl.sum() - result.final + CAP) < EPS
            fresh = targets[(targets.tier == tier) & (targets.rule == rule)
                            & (pd.to_datetime(targets.signal) + pd.Timedelta(days=2) >= pd.Timestamp(result['first']))]
            assert len(fresh) == cov[(cov.tier == tier) & (cov.rule == rule) & (cov.period == period)].selected.item()
    print('Hedge tables verified.', len(summary), 'accounts and', len(trades), 'base paired positions.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    if args.verify:
        verify()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    m, s, targets = prepare(args.freeze)
    if args.freeze:
        print('Frozen weekly carry schedules.', sha(OUT/FIXED[-1]))
        return
    settlements(m)
    s.add_hours(m)
    accounts, details = [], []
    for (tier, rule), plan in targets.items():
        for period in ('whole', 'late'):
            for test in TESTS:
                accounts.append(replay(m, s, plan, tier, rule, period, *m.span(period), test,
                                       details if test == 'base' else None))
        for first, last in m.restart():
            accounts.append(replay(m, s, plan, tier, rule, 'restart', first, last, 'base'))
    put(RESULTS[0], accounts, OUT)
    put(RESULTS[1], details, OUT)
    verify()


if __name__ == '__main__':
    main()
