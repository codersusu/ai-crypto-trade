"""Descriptive audit only. Could the settled negative-rate flag see upcoming squeezes?

Follow each actual short carried into the UTC day, even if it is later cut.
Use the same 25/50/100% price changes as in the paired event study. No change
to the decision rule, P&L, or set of eligible contracts is made here.
"""
from pathlib import Path
import sys
from itertools import product

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'engine/nine'))
from lab9 import load_locked, scenario, run, np, pd, csv, OUT, IN
from tape9 import bounds, hours
from ledger8 import prepare, audit
from book import export

POOLS = ('core', 'matched', 'hot', 'replace')
RULES = ('open', 'limit', 'veto', 'guard')


def reviewed_high(m):
    keys, _, upper = bounds(m)
    minute = csv(IN / 'envelope.csv.gz')
    t = m.idx.get_indexer(pd.to_datetime(minute.date))
    idx = m.fc.columns.get_indexer(minute.symbol) + m.s
    stale = (idx < m.s) | (m.buf[0, t, idx] <= 0)
    idx[stale] = m.fc.columns.get_indexer(minute.loc[stale, 'symbol'] + '@') + m.s
    cells = t * m.n + idx
    rows = np.searchsorted(keys, cells)
    assert np.array_equal(keys[rows], cells)
    np.maximum.at(upper, (rows, minute.hour.to_numpy()), minute.high.to_numpy())
    return keys, upper


def main():
    m, r, _, plans = load_locked()
    prepare(m)
    tape = hours(m)
    keys, high = reviewed_high(m)
    totals, examples = [], []
    check = csv(OUT / 'single_exit.csv').set_index(['name', 'period', 'condition'])
    with scenario(m, tape, 'base'):
        for pool, rule, period in product(POOLS, RULES, ('whole', 'late')):
            name = pool + '_' + rule
            s, y, j = run(m, plans, name, period, tape=tape, mode='full', gate=False)
            assert not s['ruin'] and s['miss'] == 0
            h = audit(m, plans[name], 1000, y, j, tape, 'base', gate=False)
            rows = np.nonzero(h.pre < 0.)[0]
            dates, col = h.g[rows], h.j[rows]
            index = np.searchsorted(keys, h.keys[rows])
            assert np.array_equal(keys[index], h.keys[rows])
            prior = r.neg[dates - 1, col - m.s]
            known_later = r.neg[dates, col - m.s]
            on_book = h.post[rows] < 0.
            assert len(rows) == check.at[(name, period, 'all'), 'short_cells']
            assert prior.sum() == check.at[(name, period, 'negative'), 'short_cells']
            start = m.buf[1, dates - 1, col]
            assert (start > 0).all()
            # Before session 01 the previous short is in place. During 01 and
            # 02 hourly bars cannot establish the exact order of trades. From
            # 03 through 23 a short exists only if the post-trade units < 0.
            rise = high[index] / start[:, None] - 1.
            peak = rise.max(1)
            for threshold in (.25, .50, 1.):
                crossed = peak >= threshold
                first = np.argmax(rise >= threshold, axis=1)
                before = crossed & (first == 0)
                unclear = crossed & (first >= 1) & (first < 3)
                after = crossed & (first >= 3)
                exposed = before | (after & on_book)
                assert np.array_equal(crossed, before | unclear | after)
                tag = dict(name=name, period=period, jump=threshold)
                totals.append(dict(**tag, at_open=len(rows), alerted=prior.sum(), events=crossed.sum(),
                                   prior_alert=(crossed & prior).sum(),
                                   same_day_only=(crossed & ~prior & known_later).sum(),
                                   neither=(crossed & ~prior & ~known_later).sum(),
                                   before_cut=before.sum(), uncertain=unclear.sum(),
                                   after_exit=(after & ~on_book).sum(), still_short=(after & on_book).sum(),
                                   confirmed=exposed.sum(), confirmed_prior=(exposed & prior).sum(),
                                   prior_fraction=(crossed & prior).sum() / max(prior.sum(), 1),
                                   clean_fraction=(crossed & ~prior).sum() / max((~prior).sum(), 1)))
                example = pd.DataFrame(dict(day=m.idx[dates[crossed]], symbol=m.fc.columns[col[crossed] - m.s],
                                    seen_before=prior[crossed], seen_by_close=known_later[crossed],
                                    first_hour=first[crossed], still_short=on_book[crossed],
                                    confirmed=exposed[crossed], peak=peak[crossed]))
                examples.append(example.assign(**tag))
    totals = pd.DataFrame(totals)
    assert (totals.prior_alert + totals.same_day_only + totals.neither == totals.events).all()
    assert (totals.after_exit + totals.uncertain + totals.confirmed == totals.events).all()
    export('warnings.csv', totals, folder=HERE)
    export('warning_cases.csv.gz', pd.concat(examples, ignore_index=True), folder=HERE)
    print(totals.query("period=='whole' and name=='replace_limit'").round(5).to_string(index=False))


if __name__ == '__main__':
    main()
