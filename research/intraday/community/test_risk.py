from __future__ import annotations

import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

from fill_tables import align_risk
from public_fills import tokenise
from public_risk import group
from datetime import date


class TestRisk(unittest.TestCase):
    def test_sides(self):
        x = pd.DataFrame(
            dict(key=["x", "y", "z"], liquidated=[7, 4, 3], net=[1, -1, 0])
        )
        z = align_risk(
            x, pd.DataFrame(dict(key=["y", "x"], market=[1, 4], backstop=[0, 2]))
        )
        self.assertEqual(z.liquidated.tolist(), [6, 1, 0])
        self.assertEqual(z.both_roles.tolist(), [7, 4, 3])
        self.assertTrue(z.net.equals(x.net))

    def test_lossless(self):
        names = [str(i) for i in range(5000)]
        ids = tokenise(names).astype(object)
        self.assertGreater(sum(b"\x00" in v for v in ids), 100)
        table = pd.DataFrame(
            dict(
                address=names,
                timestamp=pd.Timestamp("2026-01-03T00:00:00Z"),
                coin="BTC",
                dex="hyperliquid",
                price=100.0,
                size=1.0,
                liquidation_method="market",
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            q = Path(tmp) / "source.parquet"
            table.to_parquet(q, index=False)
            res = group(q, date(2026, 1, 1))
            res.to_parquet(q, index=False)
            p = pd.read_parquet(q)
        self.assertTrue(p.key.is_unique)
        expected = pd.Index(ids)
        np.testing.assert_array_equal(
            np.sort(expected.get_indexer(p.key)), np.arange(len(ids))
        )
        np.testing.assert_array_equal(
            expected.get_indexer(tokenise(names)), np.arange(len(ids))
        )
