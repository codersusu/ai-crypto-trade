"""Export only the derived fields for a small public replay of frozen round 9 cases.

Run after the full offline reproduction. No positions, fills, returns or future
eligibility are provided to the public simulator. Missing keys are hard errors.
"""
from pathlib import Path
import sys
import hashlib
from itertools import product

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'engine/nine'))
from lab9 import load_locked, indices, scenario, run, np
from keys8 import relevant
from tape9 import hours
from reference8 import signed_rates

POOLS = ('core', 'matched', 'hot', 'replace')
KINDS = ('open', 'limit', 'veto', 'guard')


def build():
    m, r, pools, plans = load_locked()
    tape = hours(m)
    days = indices(m, 'whole')
    offset = days[0] - 8
    signal = np.arange(offset, days[-1] - 1)
    # The six warm-up days precede the published admission log. For every
    # subsequent signal use the public CSV, including excluded candidates.
    ids = pools['wide72'][signal]
    d, k = np.nonzero(ids >= 0)
    j = ids[d, k]
    t = signal[d]
    warm = ids[:6]
    data = dict(symbol=m.fc.columns.to_numpy(dtype=str), rules=m.rules[m.s:],
                warm=warm, warm_flow=r.flow[signal[:6, None], warm],
                warm_hot=r.hot[signal[:6, None], warm],
                vol=np.maximum(.015, r.vol[t, j]), veto=r.neg[t + 1, j])
    assert np.isfinite(data['vol']).all()
    # Sparse only for execution. Include every target, including ones refused,
    # and otherwise unselected names retained in inventory. Never use these
    # indices as an eligibility filter or as a source of portfolio weights.
    from restarts8 import starts
    periods = ['whole', 'late'] + [(i, i + 719) for i in starts(m, 'monthly')]
    keys = np.zeros(m.n * m.t, bool)
    for fund in ('base', 'none', 'cap'):
        with scenario(m, tape, fund):
            for pool, kind in product(POOLS, KINDS):
                name = pool + '_' + kind
                ii, w = plans[name]
                row, col = np.nonzero(w[days - 2])
                keys[days[row] * m.n + ii[days[row] - 2, col]] = True
                for period in periods:
                    stats, _, trades = run(m, plans, name, period, tape=tape, mode='full', gate=False)
                    assert stats['miss'] == 0 and not stats['ruin']
                    end = days[-1] if isinstance(period, str) else period[1]
                    keys[relevant(m, trades, end)] = True
                    keys[m.idx.get_indexer(trades.time) * m.n + trades.id.to_numpy()] = True
    days, symbol = np.divmod(np.flatnonzero(keys), m.n)
    assert days.min() >= offset + 8 and symbol.min() >= m.s
    data.update(day=(days - offset).astype('i2'), asset=(symbol - m.s).astype('i2'),
                daily=m.buf[:3, days, symbol], windows=tape[:4, days, symbol])
    base = signed_rates(m, 'base')[:, :, days, symbol]
    assert np.array_equal(base[0], -base[1])
    data['flow_pay'] = base[0]
    # Store only the adjustment to receipts in capped scenarios.
    data['cap_delta'] = signed_rates(m, 'cap')[:, :, days, symbol] - base
    dest = HERE / 'public9.npz'
    np.savez_compressed(dest, **data)
    print(len(days), 'execution keys', len(t), 'candidate states',
          dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == '__main__':
    build()
