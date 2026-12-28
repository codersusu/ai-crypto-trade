"""Hold the pre-existing 5% short limit fixed. Supplementary diagnostics only.
No row in this script is part of the 99 candidate gate.
"""
from itertools import product
import sys
import numpy as np
import pandas as pd

from audit_margin import GUARD
from hourly import execution, hourly_data
from suite import CAPS, CUTOFF, OUT7, Research, csv, export, setup, simulate

KEY = ['name', 'cap', 'period']
TERMS = ('whole', 'late')


def summarize(v, cap):
    nav = v[:, 0]
    peak = np.maximum.accumulate(np.r_[cap, nav])[1:]
    return dict(cagr=(nav[-1]/cap)**(365./len(nav))-1., dd=(1.-nav/peak).max(), final=nav[-1],
                miss=int(v[:,23].sum()), ruin=int(v[:,11].sum()),
                hit500=int(((v[:,17]>0) & (1.05*v[:,17]*5.>=v[:,19])).sum()),
                days_with_short=int((v[:,3]>0).sum()),
                short_mean=(v[:,3]/np.maximum(nav,1.e-9)).mean(), trades=int(v[:,6].sum()))


def restart(m, plans, freq, tape=None):
    if freq == 'monthly':
        start = pd.date_range('2021-01-01', '2025-01-01', freq='MS')
        capitals = CAPS
    else:
        start = pd.date_range('2021-01-01', pd.Timestamp(CUTOFF)-pd.Timedelta(days=719))
        capitals = (100,)
    ids = m.idx.get_indexer(start)
    assert ids.min() > 2 and ids.max()+719 < m.t
    rows = []
    for name, cap in product(GUARD, capitals):
        for date, i in zip(start, ids):
            v = simulate(m, plans[name], (i, i+719), cap, guard=True, mode='array', tape=tape)
            rows.append(dict(name=name, cap=cap, start=date, freq=freq,
                             fills='daily' if tape is None else 'hourly', **summarize(v, cap)))
    print('guard restart', freq, 'hourly' if tape is not None else 'daily', len(rows), flush=True)
    return rows


def run():
    from pools import generate
    m, _, _, plans = setup()
    results = []
    def scenarios(plan, case, **options):
        for name, cap, per in product(GUARD, CAPS, TERMS):
            v = simulate(m, plan[name], per, cap, guard=True, mode='array', **options)
            results.append(dict(name=name, cap=cap, period=per, scenario=case, **summarize(v, cap)))
    scenarios(plans, 'base')
    scenarios(plans, 'joint', lag=3, mult=2.)
    with m.changes(fund='half'):
        scenarios(plans, 'half')
    for key in ['exclude4', 'mature']:
        scenarios(generate(Research(m, pool=key)), key)
    rows = restart(m, plans, 'monthly')
    rows.extend(restart(m, plans, 'daily'))
    tape = hourly_data(m)
    with execution(m, tape):
        scenarios(plans, 'hourly', tape=tape)
        rows.extend(restart(m, plans, 'monthly', tape=tape))
    export('guard_stress.csv', results)
    export('guard_restarts.csv.gz', rows)


def verify():
    t = csv(OUT7/'guard_stress.csv')
    s = csv(OUT7/'stress.csv.gz')
    h = csv(OUT7/'hour_margin.csv')
    assert set(t.scenario) == {'base','joint','half','mature','exclude4','hourly'}
    assert len(t) == 6*len(GUARD)*len(CAPS)*len(TERMS) and not t.duplicated(KEY+['scenario']).any()
    for test, ref in [('base', s[s.scenario=='guard']), ('hourly', h[h.test=='guard'])]:
        got = t[t.scenario==test].set_index(KEY).sort_index()
        fields = ['cagr','final','dd','trades','miss','ruin']
        expected = ref.set_index(KEY).loc[got.index]
        np.testing.assert_allclose(got[fields], expected[fields], atol=2.e-8, rtol=1.e-10)
    r = csv(OUT7/'guard_restarts.csv.gz')
    keys = ['name','cap','start','fills','freq']
    assert len(r) == 4*(49*3*2+1467) and not r.duplicated(keys).any()
    np.testing.assert_allclose(r.cagr, (r.final/r.cap)**(365./720)-1.)
    paired = r[(r.fills=='daily') & (r.cap==100)].set_index(['name','start'])
    monthly = paired[paired.freq=='monthly']
    names = ['cagr','dd','final','trades','hit500','days_with_short','short_mean']
    np.testing.assert_allclose(monthly[names], paired[paired.freq=='daily'].loc[monthly.index, names])
    for (freq, fills), group in r.groupby(['freq','fills']):
        assert group.groupby(['name','cap']).size().eq(49 if freq=='monthly' else 1467).all()
        print('checked guard', freq, fills, len(group), 'missing order attempts', group.miss.sum())


if __name__ == '__main__':
    if '--check' not in sys.argv:
        run()
    verify()
