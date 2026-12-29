"""Original C++ source identity, supplemental barriers and prefix invariance."""

from __future__ import annotations
import hashlib
from pathlib import Path
import unittest
import numpy as np
from execution import Case, DAY, replay
from ledger import verify
from channels import all_extra
from recipes import W, Signals

ORIGINAL = "76b9b64dcad4af235601a22a205a671916bb1b6066557dad2850ea23b2bf5301"


def baseline(s):
    skip = False
    keep = []
    for line in s.splitlines(keepends=True):
        if line.startswith("#ifdef CHANNEL_REPLAY"):
            skip = True
        elif line.startswith("#else") or line.startswith("#endif"):
            skip = False
        elif not skip:
            keep.append(line)
    return "".join(keep)


class TestChannels(unittest.TestCase):
    def setUp(self):
        self.x = np.tile(np.array([1000000] * 4 + [100000], dtype="i4"), (DAY, 1))
        self.g = np.tile(
            np.array([100.0, 1.0e6, 5.0, -1.0, 0.0, 0.0, 105.0, 95.0, 100.0, 0.0]),
            (1440, 1),
        )
        self.z = Case(0, 0)

    def simulate(self, kind, side=1, exit_long=(), sl=0, tp=0, channels=True):
        book = Signals(
            np.array([[0, side, sl, tp, 0, 0, kind]], dtype=float),
            np.array(exit_long, dtype="i4"),
            np.array([], dtype="i4"),
        )
        d, r, f = replay(book, self.x, self.g, self.z, 0, 1, channels=channels)
        verify(d, r, f, self.z, self.g, self.x)
        return r.iloc[0]

    def test_primary_identity(self):
        source = Path(__file__).with_name("account.cpp").read_text()
        self.assertEqual(
            hashlib.sha256(baseline(source).encode()).hexdigest(), ORIGINAL
        )
        with self.assertRaises(AssertionError):
            self.simulate(3, channels=False)
        for k in (0, 1, 2):
            a = self.simulate(k, exit_long=[42], sl=99, tp=102)
            b = self.simulate(k, exit_long=[42], sl=99, tp=102, channels=False)
            np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())

    def test_joel_threshold(self):
        self.x[15, 2] = 996000
        r = self.simulate(3)
        self.assertEqual(r.reason, 3)
        self.assertEqual(r.exit, 18)
        self.assertAlmostEqual(r.target, 100.5)
        self.assertAlmostEqual(r.stop, 99.6)
        self.x[16, 2] = 995000
        r = self.simulate(3, side=-1)
        self.assertEqual(r.exit, 19)
        self.assertEqual(r.reason, 4)

    def test_close_only(self):
        self.x[600, 1] = 1020000
        self.g[15, 0] = 101.0
        self.g[30, 0] = 101.01
        self.assertEqual(self.simulate(5).exit, 1802)
        self.g[15, 0] = 98.0
        self.assertEqual(self.simulate(5, side=-1).exit, 902)

    def test_delayed_protection(self):
        self.x[2, 1] = 1015000
        self.x[8, 1] = 1010000
        self.x[10, 2] = 995000
        self.x[901, 2] = 995000
        self.x[902, 2] = 995000
        self.assertEqual(self.simulate(6, sl=99, tp=102).exit, 905)
        self.x[8, 1] = 1000000
        self.assertEqual(self.simulate(6, sl=99, tp=102).exit, 14402)

    def test_longer(self):
        self.assertEqual(self.simulate(4, exit_long=[300]).exit, 14402)
        self.assertEqual(self.simulate(8, exit_long=[300]).exit, 18002)
        self.x[17777, 2] = 985000
        self.assertEqual(self.simulate(8, exit_long=[300]).exit, 17780)
        self.assertEqual(self.simulate(7, exit_long=[300]).exit, 18002)

    def test_future_prefix(self):
        rng = np.random.default_rng(20261229)
        n = W + 1440 * 12
        z = rng.normal(0, 0.0007, n)
        o = np.exp(np.cumsum(z) + 5.0)
        c = o * np.exp(rng.normal(0, 0.001, n))
        q = rng.uniform(100, 300, n)
        x = np.column_stack(
            [
                o,
                np.maximum(c, o) * 1.001,
                np.minimum(c, o) * 0.999,
                c,
                q,
                c * q,
                q * 0.1,
                q * 0.5,
                c * q * 0.5,
            ]
        )
        a = all_extra(x)
        cut = 8 * 1440
        b = all_extra(x[: W + cut])
        for name, f in b.items():
            first = a[name].prefix(cut)
            np.testing.assert_array_equal(f.tickets, first.tickets, err_msg=name)
            np.testing.assert_array_equal(f.long_close, first.long_close)
            np.testing.assert_array_equal(f.short_close, first.short_close)
        self.assertTrue(len(a["JOEL"].tickets) > 0)
        self.assertFalse(np.array_equal(a["JOEL"].tickets, a["JOEL_LIVE"].tickets))


if __name__ == "__main__":
    unittest.main()
