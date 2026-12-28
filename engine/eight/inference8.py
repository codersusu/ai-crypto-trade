"""Paired circular calendar blocks, preserving clusters and overlapping observations."""
from functools import lru_cache
import numpy as np

DRAWS = 5000
BLOCKS = (30, 90)


@lru_cache(maxsize=24)
def indices(n, block):
    k = (n+block-1)//block
    rng = np.random.default_rng(800023 + n*113 + block)
    return rng.integers(0, n, size=(DRAWS, k), dtype=np.int32)


def totals(x, block):
    """Same draws for every series of a given length. Trim the last block."""
    n = len(x)
    where = indices(n, block)
    v = np.cumsum(np.r_[0., x, x[:block]])
    sums = (v[where+block] - v[where]).sum(axis=1)
    if n%block:
        last = where[:, -1]
        sums -= v[last+block] - v[last+n%block]
    return sums


def means(x, block):
    z = np.asarray(x, dtype=float)
    ok = np.isfinite(z)
    num = totals(np.where(ok, z, 0.), block)
    den = totals(ok*1., block) if not ok.all() else len(z)
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den>0)


def interval(x, prefix=''):
    assert np.isfinite(x).sum() > .9*len(x)
    q = np.nanquantile(x, [.025, .5, .975])
    return dict(zip([prefix+k for k in ('lo', 'mid', 'hi')], q))
