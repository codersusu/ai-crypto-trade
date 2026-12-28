"""One USDT account. Perpetual hourly fills and side-specific cash settlements."""
from contextlib import contextmanager
from functools import lru_cache
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path
from flow8 import np, pd, ROOT, NAMES, SPANS, IN, csv
from hourly import hourly_data
from suite import remetrics
from simulate import EXTRA

FIELDS = EXTRA + ('blocked valid_long valid_short equity_before small_cut small_add '
                  'at_fill unavailable add_scale').split()
COUNT = 17 + len(FIELDS)
assert COUNT == 34


@lru_cache(maxsize=1)
def kernel():
    with tempfile.TemporaryDirectory() as work:
        path = str(Path(work) / 'portfolio.so')
        subprocess.run(['g++', '-std=c++17', '-O3', '-shared', '-fPIC', '-Wall',
                        str(ROOT/'engine/eight/portfolio.cpp'), '-o', path], check=True)
        s = ct.CDLL(path).run8
    P, I, D = ct.c_void_p, ct.c_int, ct.c_double
    s.argtypes = [P, P, I, I, P, P, I, I, I, I, D, D, D, D, I, D, P, P, I, P, D, P]
    s.restype = I
    return s


def sessions(m, supplement=True):
    assert m.src == 'binance' and hasattr(m, 'buf')
    tape = hourly_data(m)
    tape.resize((8, m.t, m.n), refcheck=False)
    if supplement:
        # Supplemental tapes fill previously unavailable hours only. They are
        # deliberately excluded from signal construction and universe ranking.
        add = csv(IN/'execution.csv')
        day = m.idx.get_indexer(pd.to_datetime(add.time, unit='ms'))
        j = pd.Index(m.symbol).get_indexer('p.' + add.symbol)
        assert (day>=0).all() and (j>=m.s).all() and (add.slots==7).all()
        for h in (1, 2):
            k = 2*h-2
            assert np.all(tape[k,day,j]<0.)
            tape[k,day,j] = add['px'+str(h)]
            tape[k+1,day,j] = np.minimum(add['v'+str(h-1)], add['v'+str(h)])
    if m.expanded:
        # Legacy symbols share the same tape only on the disjoint earlier dates.
        for j, symbol in enumerate(m.symbol[m.s:], m.s):
            if symbol.endswith('@') and symbol[:-1] in m.symbol:
                ix = m.symbol.index(symbol[:-1])
                mask = m.buf[0, :, j] > 0.
                assert not (m.buf[0, mask, ix] > 0.).any()
                tape[:4, mask, j] = tape[:4, mask, ix]
    return tape


@contextmanager
def scenario(m, tape, fund='base', **changes):
    """00 and 01 settlements precede reductions, 02 precedes additions.
    Hourly receipts may be scaled without reducing the opposite side's payment.
    """
    assert m.phase == 'base' and not getattr(m, 'insession', False)
    with m.changes(fund=fund, **changes):
        if tape is None:
            yield
            return
        assert tape.shape == (8, m.t, m.n) and tape.dtype == np.float64 and tape.flags.c_contiguous
        old = m.buf[[6, 8]].copy()
        try:
            m.insession = True
            for side, amounts in enumerate(m.amounts(fund)):
                for h in (1, 2):
                    event = m.sum_event(np.where(m.hours == h, amounts, 0.))
                    tape[3 + side*2 + h, :, m.s:] = event
                    m.buf[6 + side*2, :, m.s:] -= event
            yield
        finally:
            m.buf[[6, 8]] = old
            m.insession = False


def summary(v, cap):
    long = v[:, 2] > 1.e-8
    short = v[:, 3] > 1.e-8
    assert np.array_equal(v[:, 7], v[:, [23, 29, 30, 31, 32]].sum(axis=1))
    prev = np.maximum(1.e-8, np.r_[cap, v[:-1, 0]])
    r = remetrics(v, cap)
    r['net_funding'] = r.pop('fund')
    r['damage_year'] = float((v[:, 9]/prev).mean()*365)
    r['price_year'] += r['damage_year']
    return dict(**r, both=int((long & short).sum()), one=int((long ^ short).sum()),
                empty=int((~(long | short)).sum()), blocked=int(v[:, 25].sum()),
                min_cut=int(v[:, 29].sum()), min_add=int(v[:, 30].sum()),
                reject_session=int(v[:, 31].sum()), missing_open=int(v[:, 32].sum()),
                gross_max=float(np.max((v[:, 2]+v[:, 3])/prev)),
                net_abs=float((abs(v[:, 2]-v[:, 3])/prev).mean()),
                min_open=float((v[:, 28]/prev).min()),
                days_underfunded=int(((v[:, 16]>0)&((v[:, 26]<6)|(v[:, 27]<6))).sum()))


def replay(m, plan, period, cap=1000, *, tape=None, gate=True, lag=2, mult=1.,
           part=.0002, minorder=5., penalty=.05, participation=.0001, mode='summary'):
    span = SPANS[period] if isinstance(period, str) else period
    a, b = [m.idx.get_loc(v) if not isinstance(v, (int, np.integer)) else int(v) for v in span]
    assert (tape is not None) == getattr(m, 'insession', False)
    ids, w = plan
    assert lag in (2, 3) and lag <= a <= b < m.t and cap > 0 and minimum_ok(mult, part, participation)
    assert ids.shape == w.shape and ids.shape[0] == m.t and ids.dtype == np.int32 and w.dtype == np.float64
    assert ids.flags.c_contiguous and w.flags.c_contiguous and m.rules.flags.c_contiguous and m.buf.flags.c_contiguous
    v = np.zeros((b-a+1, COUNT))
    full = mode == 'full'
    orders = np.zeros(((b-a+1)*min(220, 2*m.n)+10 if full else 0, 10))
    missing = getattr(m, 'missing', None)
    if missing is not None:
        assert missing.dtype == np.uint8 and missing.shape == (m.t,m.n) and missing.flags.c_contiguous
    n = kernel()(m.buf.ctypes.data, m.rules.ctypes.data, m.t, m.n, ids.ctypes.data, w.ctypes.data,
                 ids.shape[1], a, b, lag, cap, mult, part, minorder, int(gate), penalty,
                 v.ctypes.data, orders.ctypes.data, len(orders),
                 None if tape is None else tape.ctypes.data, participation, None if missing is None else missing.ctypes.data)
    assert n >= 0 and np.isfinite(v).all()
    if mode == 'array':
        return v
    stats = summary(v, cap)
    if mode == 'summary':
        return stats
    days = pd.DataFrame(v, index=m.idx[a:b+1], columns=m.names + FIELDS).rename_axis('date')
    if mode == 'days':
        return stats, days
    assert full and n <= len(orders)
    df = pd.DataFrame(orders[:n], columns='time id units price cost position kind cash signal session'.split())
    df['id'] = df.id.astype('i')
    for field in ('time', 'signal'):
        df[field] = m.idx[df[field].astype(int)]
    df.loc[df.kind == 2, 'signal'] = pd.NaT
    df['symbol'] = np.array(m.symbol)[df.id]
    return stats, days, df


def minimum_ok(mult, part, participation):
    return mult > 0. and 0. < part <= 1. and 0. < participation <= 1.


def run(m, plans, name, period, cap=1000, **kwargs):
    kwargs.setdefault('gate', name in NAMES)
    return replay(m, plans[name], period, cap, **kwargs)
