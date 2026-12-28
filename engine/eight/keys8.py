"""Case list and archive requirements for the independent, intra-hour audit."""
from itertools import product
from flow8 import np, pd, NAMES, MAIN, CAPS, DATA, CACHE, Book, Lab, locked, write
from execution8 import sessions, scenario, run
from accounts8 import ALL, CONFIGS, STRESS, FOLLOW


def checks():
    # Normal, ex-4 plus capped receipts, zero income+expense, and their overlap.
    for pool, fund in CONFIGS[:4]:
        for name, cap, window in product(ALL, CAPS, MAIN):
            for test in ('ordinary','joint'):
                yield pool, fund, name, cap, window, test
        if fund != 'none':
            for name, cap, window in product(FOLLOW, CAPS, ('whole','late')):
                yield pool, fund, name, cap, window, 'thin'
    for name in NAMES:
        for period in MAIN:
            yield 'base', 'base', name, 100, period, 'no_gate'


def relevant(m, trades, end):
    """Union of every hour with inventory before, inside or after fills.

    A completed exit counts on the execution date unless the listing vanished.
    A reversal is one instrument on that day. Generate sparse holding intervals.
    """
    t = m.idx.get_indexer(trades.time)
    j = trades.id.to_numpy()
    k = np.lexsort((np.arange(len(t)),t,j))
    t, j = t[k], j[k]
    pos = trades.position.to_numpy()[k]
    gone = trades.kind.to_numpy()[k] == 2
    normal = np.flatnonzero((pos != 0.) & ~gone)
    t2 = np.r_[t[1:], end]
    same = np.r_[j[1:]==j[:-1],False]
    t2 = np.where(same, t2-np.r_[gone[1:],False], end)
    n = (t2[normal]-t[normal]+1).astype(int)
    assert (n >= 1).all()
    # Vectorized ranges, may include the old and new sides of one reversal.
    days = (np.repeat(t[normal] - np.cumsum(n) + n, n) + np.arange(n.sum()))
    return days*m.n + np.repeat(j[normal],n)


def main():
    m = Book()
    p, drop, _, _ = locked(Lab(m))
    tape = sessions(m)
    held = np.zeros(m.n*m.t, bool)
    gaps = np.zeros_like(held)
    cases = list(checks())
    seen = 0
    for fee in ('base','cap','none'):
        with scenario(m, tape, fee):
            for pool, fund, name, cap, period, test in cases:
                if fund != fee:
                    continue
                plans = p if pool == 'base' else drop
                stats, days, j = run(m, plans, name, period, cap, tape=tape, mode='full', **STRESS[test])
                seen += 1
                if len(j) and not stats['ruin']:
                    keys = relevant(m, j, m.idx.get_loc(days.index[-1]))
                    if seen % 23 == 1:
                        from hourly import pack_risk
                        np.testing.assert_array_equal(np.unique(keys), np.array(sorted(
                               day*m.n+col for day,col in pack_risk(m, days, j))))
                    held[keys] = True
                if stats['miss']:
                    from hourly import gaps as find_gaps
                    for day,col in find_gaps(m, plans[name], days, j, tape, STRESS[test].get('lag', 2)):
                        gaps[m.n*day+col] = True
        print('inspected',seen,'held',held.sum(),'gaps',gaps.sum(),flush=True)
    assert seen == len(set(cases))
    def listing(keys):
        return pd.DataFrame(dict(code=keys, symbol=np.asarray(m.symbol)[keys % m.n],
                                 date=m.idx[keys // m.n]))
    write('execution_gaps.csv', listing(np.flatnonzero(gaps)))
    for f in ('bounds.npz','risk_bounds.npz'):
        with np.load(DATA/f) as raw:
            assert raw['symbols'].tolist()==m.symbol
            held[raw['keys']] = False
    listing(np.flatnonzero(held)).to_csv(CACHE/'required_marks.csv',index=False)
    print('missing mark keys',held.sum(), flush=True)


if __name__ == '__main__':
    main()
