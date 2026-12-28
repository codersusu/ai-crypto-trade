"""Final risk-only extension. No fitting, changes to scores, or additions to the screen.

All 225 existing hourly paths plus 36 hourly replays of the already defined
daily short guard. Use the adverse daily extreme for a missing contract-hour
for the initial check. For the final check recover those marks from the
separate signed archive supplement. Never substitute missing execution bars.
"""
from itertools import product
import sys
import numpy as np
import pandas as pd

from hourly import execution, hourly_data, margin, pack_risk, recover_bounds
from ledger import reconcile
from suite import CAPS, DATA, OUT7, SAMPLE, csv, export, setup, simulate

KEY = ['name', 'cap', 'period', 'test']
GUARD = ('core', 'core_broad', 'focus', 'core_14broad')
OPTIONS = {'base': {}, 'joint': dict(lag=3, mult=2.),
           'thin': dict(participation=.00001), 'guard': dict(guard=True)}
MEASURES = ['bound_cells', 'uncovered', 'breach_hours', 'partial_breach',
            'shock500', 'shock_days500', 'shock_days1131', 'shock_pair_days',
            'shock_all_days', 'breach10', 'min_partial', 'jump_limit']


def select_bounds(market, days, trades, frozen):
    # Return only needed rows. Unknown cells are signaled with zero, which
    # margin() replaces with adverse daily extrema without touching prices.
    needed = pack_risk(market, days, trades)
    if not needed:
        return None
    ids = np.array(sorted(day*market.n + col for day, col in needed), dtype=np.int64)
    keys, lo, hi = frozen
    at = np.searchsorted(keys, ids).clip(max=len(keys)-1)
    known = keys[at] == ids
    low, high = lo[at], hi[at]
    low[~known], high[~known] = 0., 0.
    return ids, low, high


def run():
    market, _, _, plans = setup()
    tape = hourly_data(market)
    with np.load(DATA / 'bounds.npz') as data:
        assert data['symbols'].tolist() == market.symbol
        frozen = data['keys'], data['lo'], data['hi']
    recover_bounds(market, frozen)
    with np.load(DATA / 'risk_bounds.npz') as data:
        assert data['symbols'].tolist() == market.symbol
        other = data['keys'], data['lo'], data['hi']
    order = np.argsort(np.r_[frozen[0], other[0]])
    extended = tuple(np.concatenate((a, b))[order] for a, b in zip(frozen, other))
    assert np.all(np.diff(extended[0]) > 0) and np.all(extended[1] > 0)
    assert np.all(extended[2] >= extended[1])
    missing = set()
    cases = list(csv(OUT7 / 'hour_scenarios.csv')[KEY].itertuples(index=False, name=None))
    cases.extend(product(GUARD, CAPS, SAMPLE, ['guard']))
    records = []
    with execution(market, tape):
        for name, cap, period, test in cases:
            opt = OPTIONS[test]
            s, days, trades = simulate(market, plans[name], period, cap, tape=tape, mode='full', **opt)
            row = dict(name=name, cap=cap, period=period, test=test,
                       **{k:s[k] for k in ['final','cagr','dd','forced','miss','trades','ruin','cost','fund']})
            if len(trades) and not s['ruin']:
                info, *_ = reconcile(market, plans[name], period, cap, days, trades,
                                     hourly=True, lag=opt.get('lag', 2),
                                     tape=tape, mult=opt.get('mult', 1.))
                row.update({k:info[k] for k in ['error_nav', 'error_cash', 'error_fund',
                            'max_participation', 'max_hour_ratio', 'outside_trade_bar']})
                bounds = select_bounds(market, days, trades, frozen)
                if bounds is not None:
                    old = margin(market, cap, days, trades, bounds)
                    row.update({'initial_' + k: old[k] for k in MEASURES})
                    if old['uncovered']:
                        missing.update(bounds[0][(bounds[1] == 0).any(axis=1)].tolist())
                        bounds = select_bounds(market, days, trades, extended)
                        row.update(margin(market, cap, days, trades, bounds))
                    else:
                        row.update(old)
                    row['coverage'] = 1. - row['uncovered'] / row['bound_cells']
                    row['status'] = 'daily_fallback' if row['uncovered'] else 'hourly'
                else:
                    row.update(status='spot_only', bound_cells=0, uncovered=0)
            else:
                row['status'] = 'ruin' if s['ruin'] else 'no_trades'
            records.append(row)
            if len(records) % 40 == 0:
                print('reconstructed', len(records), flush=True)
    assert sorted(missing) == other[0].tolist()
    export('hour_margin.csv', records)


def verify():
    results = csv(OUT7 / 'hour_margin.csv').set_index(KEY).sort_index()
    original = csv(OUT7 / 'hour_scenarios.csv').set_index(KEY).sort_index()
    ledger = csv(OUT7 / 'hour_ledger.csv').set_index(KEY).sort_index()
    extra = pd.MultiIndex.from_product([GUARD, CAPS, SAMPLE, ['guard']], names=KEY)
    assert len(ledger) == 126 and len(original) == 225 and len(extra) == 36
    assert original.index.union(extra).sort_values().equals(results.index)
    assert results.index.is_unique and ledger.index.isin(original.index).all()
    for ref, columns in [(original, ['final','cagr','dd','forced','miss','trades','ruin','cost','fund']),
                         (ledger, MEASURES)]:
        np.testing.assert_allclose(results.loc[ref.index, columns], ref[columns],
                                   atol=1.e-8, rtol=1.e-10, equal_nan=True)
    measured = results[results.status.isin(['hourly', 'daily_fallback'])]
    assert measured.initial_uncovered.sum() == 637512 and measured.uncovered.sum() == 0
    complete = measured[measured.initial_uncovered==0]
    for metric in MEASURES:
        np.testing.assert_allclose(complete[metric], complete['initial_'+metric], equal_nan=True)
    assert (measured.bound_cells > 0).all() and (measured.uncovered >= 0).all()
    np.testing.assert_allclose(measured.coverage, 1.-measured.uncovered/measured.bound_cells)
    assert (measured.coverage.between(0., 1.)).all()
    assert ((measured.uncovered == 0) == (measured.status == 'hourly')).all()
    assert (measured.partial_breach <= measured.breach10).all()
    assert (measured.shock_days500 <= measured.shock_pair_days).all()
    assert (measured.shock_days500 <= measured.shock_days1131).all()
    assert (measured.shock_days500 <= measured.shock500).all()
    checked = results[~results.status.isin(['ruin', 'no_trades'])]
    assert checked.outside_trade_bar.eq(0).all()
    assert checked[['error_nav','error_cash','error_fund']].abs().max().max() < .00001
    thin = checked.index.get_level_values('test') == 'thin'
    assert (checked.max_hour_ratio <= np.where(thin, .00001, .0001)+1.e-10).all()
    print('Extended safety check', results.status.value_counts().to_dict(),
          'cells', int(measured.bound_cells.sum()), 'daily fallback', int(measured.uncovered.sum()),
          'missing order attempts', int(results.miss.sum()), 'ruin', int(results.ruin.sum()))


if __name__ == '__main__':
    if '--check' not in sys.argv:
        run()
    verify()
