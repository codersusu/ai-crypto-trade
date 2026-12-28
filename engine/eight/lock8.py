"""Form and sign targets before running accounts. Check truncated histories and independent ranks."""
from flow8 import (np, pd, ROOT, OUT, IN, OUT7, CUTOFF, MAIN, SPANS, DATA, Book, Lab, FOUR,
                   Research, write, record, fingerprint, conflict, elapsed, csv)
from scipy.stats import rankdata
import hashlib
import gc


def crosscheck(lab, p, grid):
    """Slow alternative on 2,186 days. Recompute percentile scores by asset ID,
    reselect legs and recompute stress limits without the strategy functions.
    """
    m = lab.m
    days = np.flatnonzero((m.idx >= '2020-12-30') & (m.idx <= '2026-12-24'))
    checks = []
    for key, x in grid.items():
        ids, w = p[key + '_risk']
        z = np.full(m.fc.shape, np.nan)
        for t in range(days[0] - 6, days[-1] + 1):
            values = x.raw[t]
            good = np.isfinite(values)
            if good.any():
                z[t, x.ids[t, good]] = (2.*rankdata(values[good]) - 1.) / good.sum() - 1.
        largest, changed, count = 0., 0, 0
        for t in days:
            past = z[t-6:t+1, x.ids[t]].T
            rank = np.mean(past, axis=1)
            if np.isfinite(past[:, -1]).sum() < 10:
                rank[:] = np.nan
            r = x.score[t]
            assert np.array_equal(np.isnan(rank), np.isnan(r))
            largest = max(largest, np.nanmax(np.abs(r-rank), initial=0.))
            # Stable tie break by the original liquidity order, after rounding.
            idx = np.flatnonzero(np.isfinite(rank))
            arr = np.round(rank, 12)
            changed += int((arr[idx] != r[idx]).any())
            a = sorted(idx, key=lambda j: -r[j])[:6]
            b = sorted(idx, key=lambda j: r[j])[:6]
            on = len(idx) >= 12 and r[a[-1]] > r[b[-1]]
            if not on:
                assert not x.active[t] and not w[t].any()
                continue
            assert np.array_equal(ids[t], x.ids[t, a+b] + m.s)
            count += 1
            prev = m.buf[1, t-30:t, :][:, ids[t]]
            lows = np.min(m.buf[3, t-29:t+1, :][:, ids[t]] / prev, axis=0)
            highs = np.max(m.buf[4, t-29:t+1, :][:, ids[t]] / prev, axis=0)
            factor = np.r_[np.minimum(1., lows[:6]), np.maximum(1., highs[6:])]
            stressed = factor.copy()
            stressed[6 + np.argsort(factor[6:])[-2:]] *= 6.
            pnl = np.dot(np.repeat([.05, -.05], 6), stressed-1.)
            limit = .05 * .05 * stressed.sum() - pnl
            assert abs(limit - x.need[t]) < 1.e-10
            assert np.max(abs(abs(w[t]) - .05*min(1., .8/limit))) < 1.e-12
        assert largest < 1.e-10
        checks.append(dict(signal=key, days=len(days), active=count, rank_error=largest,
                           near_rounding=changed, dev_scale=x.fixed))
    return checks


def audit(lab, p, grid):
    m = lab.m
    flags = lab.flags
    q, b = m.fq.to_numpy(), m.taker.to_numpy()
    flagday = pd.DataFrame((flags > 0) & (flags < 4)).rolling(14).sum().to_numpy()
    disputed = conflict(m)
    riskdays = pd.DataFrame(disputed).rolling(14).sum().to_numpy()
    big = (np.abs(m.fee) >= .001*elapsed(m)/8)
    d = m.dates*24 + m.hours
    assert np.unique(m.contracts.astype('i8')*m.t*24 + d).size == len(d)
    assert np.array_equal((flags > 0), np.isfinite(q) & (q > 0) & (b >= 0) & (b <= q))
    totals = []
    for year in range(2019, 2027):
        pos = m.idx.year == year
        f = flags[pos]
        k = pos[m.dates]
        totals.append(dict(year=year, days=int(pos.sum()), quoted=np.isfinite(q[pos]).sum(),
                           bad_daily=((f == 0) & np.isfinite(q[pos])).sum(), absent=(f == 1).sum(),
                           partial=(f == 2).sum(), mismatch=(f == 3).sum(), matched=(f == 4).sum(),
                           uncertain=disputed[pos].sum(), observed=int((m.est[k] == 0).sum()),
                           estimated=int((m.est[k] != 0).sum()), extreme=int(big[k].sum())))
    write('sources.csv', totals)
    schedules, samples = [], []
    for key, x in grid.items():
        ids = p[key + '_full'][0]
        allrows = np.arange(m.t)
        days, sides = np.nonzero(ids >= 0)
        sel = ids[days, sides] - m.s
        # A seven-rank signal uses twenty consecutive days of own-name flow.
        take = (days[:, None] - np.arange(20), sel[:, None])
        assert (flags[take] > 0).all()
        fallback = (flags[take] < 4).sum(1)
        uncertain = disputed[take].sum(1)
        if key.endswith('quiet'):
            for lag in range(7):
                assert lab.quiet.to_numpy()[days-lag, sel].all()
        height = np.isfinite(x.score).sum(1)
        schedules.append(pd.DataFrame(dict(signal=key, date=m.idx, eligible=height,
                            ranked=np.isfinite(x.raw).sum(1), active=x.active, stress=x.need,
                            scale=x.scale, fixed=x.fixed,
                            fallback_slots=np.bincount(days, weights=fallback, minlength=m.t).astype(int),
                            uncertain_slots=np.bincount(days, weights=uncertain, minlength=m.t).astype(int))))
        for period in ('whole', 'dev', 'post', 'late'):
            lo, hi = [m.idx.get_loc(t) - 2 for t in SPANS[period]]
            ok = (allrows >= lo) & (allrows <= hi)
            active = ok & x.active
            ix = ok[days]
            ii = np.nonzero(np.isfinite(x.raw) & ok[:, None])
            address = (ii[0], x.ids[ii])
            rate = flagday[address]
            unused = lab.peak[address]
            samples.append(dict(signal=key, period=period, days=int(ok.sum()), invested=int(active.sum()),
                  median_n=np.median(height[ok]), average_n=height[ok].mean(), scaled=int((x.scale[active]<1.).sum()),
                  mean=x.scale[active].mean(), p05=np.quantile(x.scale[active], .05), minimum=x.scale[active].min(),
                  flat=x.fixed, peak_share_median=np.nanmedian(unused), peak_share_p99=np.nanquantile(unused,.99),
                  targets=int(ix.sum()), unique=np.unique(sel[ix]).size, candidate_days=len(rate),
                  pool_any_fallback=int((rate>0).sum()), pool_fallback_days=int(rate.sum()),
                  pool_uncertain=int((riskdays[address]>0).sum()),
                  target_slots=20*int(ix.sum()), fallback_slots=int(fallback[ix].sum()),
                  targets_with_fallback=int((fallback[ix] > 0).sum()),
                  targets_with_conflict=int((uncertain[ix] > 0).sum())))
    write('sizing.csv.gz', pd.concat(schedules).query("date >= '2020-12-30'"))
    write('eligibility.csv', samples)
    # Independent cross-check of the stored totals against the R7 aggregator.
    with np.load(IN/'clock.npz') as raw:
        hourly = pd.DataFrame(dict(symbol=raw['symbols'][raw['asset']], time=raw['time'],
                                   total=raw['quote'], buy=raw['taker'], hours=raw['rows']))
        stats = dict(symbol_months=0, days=len(hourly), hours=int(raw['rows'].sum()),
                     valid=int(raw['valid'].sum()), full=int((raw['valid']==24).sum()))
    src = pd.concat([csv(DATA/k) for k in ('hours_perp.csv.gz', 'add_hours_perp.csv.gz')])
    check = src.merge(hourly, on=['symbol', 'time'], how='outer', validate='one_to_one', indicator=True)
    stats['r7_only'] = int((check._merge=='left_only').sum())
    stats['r8_only'] = int((check._merge=='right_only').sum())
    both = check[check._merge=='both']
    stats['common'] = len(both)
    stats['diff_quote'] = int((~np.isclose(both.quote, both.total, rtol=1.e-8, atol=1.e-6)).sum())
    stats['diff_buy'] = int((~np.isclose(both.taker, both.buy, rtol=1.e-8, atol=1.e-6)).sum())
    stats['symbol_months'] = int(sum(len((d:=csv(DATA/(k+'_sources.csv')))[d.side.eq('perp') &
                              d.sha256.notna() & d.kind.eq('klines') & d.step.eq('1h')])
                               for k in ('hours_core', 'hours_priority', 'hours_dec','add_hours')))
    stats['symbols'] = len(m.fc.columns)
    stats['fund_events'] = len(m.fee)
    stats['market_start'] = str(m.idx[0].date())
    stats['market_end'] = str(m.idx[-1].date())
    stats['disputed_days'] = int(disputed.sum())
    record('coverage.json', stats)
    print(stats, flush=True)


def main():
    checks = {}
    for through in ('2023-12-31', '2024-12-31', CUTOFF):
        lab = Lab(Book(through=through))
        p, grid = lab.main()
        drop, _ = lab.make(exclude=FOUR, legacy=True)
        drop['core7'] = Research(lab.m, pool='exclude4').plans['core']
        for k, (n, hashes) in checks.items():
            for strategy, entries in [('base', p), ('exclude4', drop)]:
                diff = [key for key, value in entries.items() if fingerprint(value, n) != hashes[strategy][key]]
                assert not diff, (through, k, strategy, diff)
        lock = {k: {name: fingerprint(v) for name, v in group.items()}
                for k, group in [('base', p), ('exclude4', drop)]}
        checks[through] = (lab.m.t, lock)
        print('checked prefix', through, flush=True)
        if through == CUTOFF:
            audit(lab, p, grid)
            write('signal_audit.csv', crosscheck(lab, p, grid))
            files = ['engine/eight/flow8.py', 'research/data8/clock_data.py',
                     'engine/seven/book.py', 'engine/seven/strategies.py', 'engine/core.py',
                     'engine/factors.py', 'engine/round6.py']
            programs = {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
            record('lock.json', dict(**lock, prefixes=checks, programs=programs,
                                     preregistration='b37e7ce232de873d4eeb71ff1350b5874ae5467a'))
        del lab, p, drop, grid
        gc.collect()


if __name__ == '__main__':
    main()
