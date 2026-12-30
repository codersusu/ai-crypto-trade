"""Export verified raw taker prints from the earlier public tape archive.

The only cross-project inputs are the parser hash, archive manifests and
checksum-pinned raw prints. No earlier research scores are read.
"""

import numpy as np
import pandas as pd

from agg import PP
from base import HERE, HOURS, SRC, digest, frame, opens, read, save

AUDIT = HERE.parent / "ny_audit"
WARM = pd.Timestamp("2020-02-01")
SIZE = 1440 * 9 * 8


def export():
    import zstandard as zstd

    x = opens()
    ids = read("decisions").B2
    z = x.loc[ids[ids >= 0]]
    old = frame(AUDIT / "sources" / "prints.csv.gz").rename(
        columns={"asset": "symbol", "t": "offset"}
    )
    windows = frame(AUDIT / "sources" / "print_windows.csv.gz").set_index(
        ["asset", "date", "minute"]
    )
    merged = z[["oid", "symbol", "date", "ret", "t"]].merge(
        old, on=["symbol", "date"], validate="one_to_one"
    )
    assert len(merged) == len(z) == 634
    assert (merged.side == np.sign(merged.ret)).all()
    assert (merged.parser == digest(AUDIT / "prints.cpp")).all() and (
        merged.limit == 500000
    ).all()
    assert (
        merged.offset == (pd.to_datetime(merged.date) - WARM).dt.days * 1440 + merged.t
    ).all()
    records = []
    data = {}
    active = []
    for a in merged.itertuples():
        target = AUDIT / "cache" / "prints" / (a.symbol + "_" + a.date + ".zst")
        assert digest(target) == a.parsed
        raw = zstd.ZstdDecompressor().decompress(target.read_bytes())
        bars = np.frombuffer(raw[-SIZE:], "<f8").reshape(1440, 9)
        tr = np.frombuffer(raw[:-SIZE], PP)
        assert len(tr) == a.kept and (np.diff(tr["offset"]) >= 0).all()
        assert abs(bars[a.t - 1, 3] / bars[a.t - 31, 3] - 1 - a.ret) < 1e-10
        side = np.sign(a.ret)
        result = []
        for h in (0, *HOURS):
            minute = 60 * h + 1
            off = tr["offset"] - minute * 60000
            order = side if h == 0 else -side
            g = tr[(off >= 500) & (off < 60000) & (order * tr["qty"] > 0)].copy()
            g["offset"] -= minute * 60000
            g["qty"] *= order
            usd = np.cumsum(g["qty"] * g["price"])
            # Retain exactly one guaranteed prefix, never later prints from
            # the overlapping 2-second slice following any truncated gap.
            stop = min(len(g), int(np.searchsorted(usd, a.limit) + 1))
            window = windows.loc[(a.symbol, a.date, minute)]
            total = usd[stop - 1] if stop else 0.0
            truncated = total >= a.limit and stop < window.n500
            assert stop <= window.n500 and total <= window.usd500 + 1e-4
            data[f"{a.oid}_h{h}"] = g[:stop]
            records.append(
                dict(
                    oid=a.oid,
                    hours=h,
                    n=stop,
                    n500=int(window.n500),
                    kept_usd=total,
                    truncated=truncated,
                )
            )
            if h:
                start = a.t + minute
                block = bars[start : start + 59]
                assert len(block) == 59
                q = block[:, 7] if order > 0 else block[:, 4] - block[:, 7]
                value = block[:, 8] if order > 0 else block[:, 5] - block[:, 8]
                assert (q >= -1e-7).all()
                weighted = np.divide(value, q, out=np.zeros_like(q), where=q > 1e-9)
                result.append(np.column_stack([weighted, np.maximum(q, 0.0)]))
        active.append(np.array(result))
    save(merged, SRC / "core_archives.csv.gz")
    save(pd.DataFrame(records), SRC / "core_windows.csv.gz")
    np.savez_compressed(SRC / "core_slices.npz", **data)
    np.savez_compressed(
        SRC / "core_exit.npz", oid=merged.oid.to_numpy(), sides=np.array(active)
    )


if __name__ == "__main__":
    export()
