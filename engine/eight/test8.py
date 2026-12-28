"""Hand-calculated micro accounts without data, then historical equivalence with --history."""
import sys
from flow8 import np, pd, Book, Lab, BASE, PRIMARY, locked, write, elapsed, calm
from execution8 import replay, sessions, scenario
from simulate import simulate
from core import prep


def fixtures():
    m = object.__new__(Book)
    m.idx = pd.date_range('2021-01-01', periods=10)
    m.t, m.s, m.n, m.phase = len(m.idx), 0, 2, 'base'
    m.rules = np.array([[5., 1., 1.e8, 1.]]*2)
    m.fc = pd.DataFrame(1., index=m.idx, columns=['X', 'Y'])
    m.buf = np.zeros((9, m.t, m.n))
    m.buf[:5] = 1.
    m.buf[2] = 1.e9
    # Long pays positive rates. Both in this fixture pay on hour 1 and
    # receive on hour 2. Legs reverse on the second trading day.
    m.contracts = np.repeat([0, 1], 5)
    m.dates = np.tile([2, 2, 3, 3, 3], 2)
    m.hours = np.tile([2, 3, 1, 2, 3], 2)
    m.fee = np.r_[.004, -.0005, .001, -.003, .002, -.004, .0005, -.001, .003, -.002]
    m.settle = np.ones(10)
    m.legs = m.dates*2 + m.contracts
    m.set_funding()
    np.testing.assert_array_equal(elapsed(m), np.tile([1, 1, 8, 1, 1], 2))
    assert not calm(m).iloc[7].any()
    tape = np.ones((8, m.t, m.n))
    tape[[1, 3]] = 1.e9
    p = prep(np.array([[.05, -.05], [-.05, .05]] + [[0., 0.]]*8))
    def one(case, **kwargs):
        with scenario(m, tape, case):
            return replay(m, p, (2, 4), tape=tape, mode='array', **kwargs)
    v = one('base')
    np.testing.assert_array_equal(v[:, 6], [2, 4, 2])
    np.testing.assert_allclose(v[:, 5], [.05, -.10 + .196, 0.])
    np.testing.assert_allclose(one('half')[:, 5], [.025, -.10 + .196*.5, 0.])
    np.testing.assert_allclose(one('cap')[:, 5], [.0125, -.10 + 98*.000125, 0.])
    np.testing.assert_allclose(one('debit')[:, 5], [0., -.10, 0.])
    np.testing.assert_allclose(one('none')[:, 5], 0.)
    assert (one('none', cap=99)[:, 0] == 99.).all()
    m.rules[1, 1] = 3.
    a = one('none', cap=100)
    assert a[0, 25] and a[0, 26] == 1 and a[0, 27] == a[0, 6] == 0
    b = one('none', cap=100, gate=False)
    assert b[0, 2] == 5. and b[0, 3] == 0.
    m.rules[1, 1] = 1.
    tape[2, 2, 1] = -1.
    v = one('none')
    assert v[0, 23] == 1 and v[0, 2] == 50 and v[0, 3] == 0 and not v[0, 25]
    tape[2, 2, 1] = 1.
    tape[3, 2, 1] = 250000.
    v = one('none')
    assert v[0, 24] == 1 and v[0, 3] == 25
    tape[3] = 1.e9
    m.buf[0, 3, 1] = 0.
    v = one('none')
    assert v[1, 9] == 2.5 and v[1, 25] == v[1, 22] == 1 and not v[1, 2:4].any()
    m.buf[0, 3, 1] = 1.
    m.buf[4, 2, 1] = 21.
    v = one('none')
    assert v[0, 11] and not v[:, 0].any()
    print('passed funding, preflight, missing hour, partial, delist, liquidation fixtures')


def history():
    m = Book()
    p, drop, _, _ = locked(Lab(m))
    tape = sessions(m)
    rows = []
    for path in ('daily', 'hourly'):
        tt = tape if path == 'hourly' else None
        for fund in (['base', 'none'] if tt is not None else ['base', 'none', 'cap', 'debit']):
            with scenario(m, tt, fund):
                for name in ('volume_all_old', 'core7', BASE, PRIMARY):
                    for cap in (100, 1000, 10000):
                        for kw in (dict(), dict(lag=3, mult=2.)):
                            opts = dict(mode='array', **kw)
                            ref = simulate(m, p[name], 'whole', cap, tape=None if tt is None else tt[:6], **opts)
                            new = replay(m, p[name], 'whole', cap, tape=tt, gate=False, **opts)[:, :25]
                            np.testing.assert_array_equal(ref, new)
                            rows.append(dict(name=name, cap=cap, path=path, fund=fund, lag=kw.get('lag',2),
                                             days=len(new), fields=25, error=float(np.max(abs(ref-new)))))
    write('engine_audit.csv', rows)
    print('historical equivalence', len(rows))


if __name__ == '__main__':
    fixtures()
    if '--history' in sys.argv:
        history()
