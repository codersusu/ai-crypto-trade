"""Minute grids store absolute settlement seconds relative to the tape start."""

from __future__ import annotations

import numpy as np


def assert_clock(y):
    assert y.ndim == 2 and y.shape[1] == 10
    assert np.isfinite(y[:, 3]).all()
    k = np.flatnonzero(y[:, 3] >= 0)
    np.testing.assert_array_equal(y[k, 3] // 60, k)
    assert (y[y[:, 3] < 0, 3] == -1).all()
    return len(k)


def trim_minutes(y, k):
    """Keep the original second within the minute, never shift inactive -1."""
    assert isinstance(k, (int, np.integer)) and 0 <= k < len(y)
    assert_clock(y)
    if not k:
        return y
    out = y[k:].copy()
    keep = out[:, 3] >= 0
    out[keep, 3] -= 60 * k
    assert_clock(out)
    assert keep.sum() == (y[k:, 3] >= 0).sum()
    return out
