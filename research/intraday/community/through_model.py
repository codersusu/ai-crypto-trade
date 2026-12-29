"""An isolated passive-entry replay conditioned on opposite-side raw trades.

Leave the baseline compiler, cash ledger and stored aggregate tapes unchanged.
The new array is consulted only *after* submission and the acceptance proxy.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import runpy
import tempfile

import numpy as np
from quotes import CACHE, ROOT, sha
import post_model

MODES = {"signed_second": (3, 100), "signed_ms": (2, 100), "all_printed": (3, 1)}
PIN = "f4a3aa9de4c839a534c2fb7bd4e8ed94cb8e20762e25430211ba50fe06b28785"


def flow_for(raw, book):
    t = book.tickets[:, 0].astype("i8")
    side = book.tickets[:, 1]
    assert raw.ndim == 3 and raw.shape[1:] == (2, 4)
    assert np.isin(side, [-1.0, 1.0]).all() and (t >= 0).all() and (t < len(raw)).all()
    return raw[t, (side < 0).astype("i8")]


def conditions(z, mode):
    col, divisor = MODES[mode]
    # The scanner reports ETH times 10^8. A 0.001 lot costs 100,000 units.
    capacity = z[:, col] // (100000 * divisor)
    m = np.column_stack((z[:, 0], z[:, 1] // 1000, capacity))
    assert np.all((z[:, 1] > 2000) & (z[:, 1] <= 57000))
    assert ((z[:, 1] == 57000) == (z[:, 2] == 0)).all()
    assert ((z[:, 3] >= z[:, 2]) & (z[:, 2] >= 0)).all()
    assert (m >= 0).all() and (m < np.iinfo("i4").max).all()
    return np.ascontiguousarray(m, dtype="i4")


def edit(s, a, b):
    if s.count(a) != 1:
        raise ValueError(f"review posted replay at {a!r}")
    return s.replace(a, b)


def source():
    code = post_model.source().decode()
    code = edit(code, "I *outcome)", "I *outcome, const I *proof)")
    start = code.index("    for (entry = arrival; entry < cancel; ++entry)")
    stop = code.index("    if (!live)", start)
    assert (
        "actual.dollars" in code[start:stop] and "outcome[i] = -2;" in code[start:stop]
    )
    code = (
        code[:start]
        + """
    const I *event = proof + 3*i;
    if (event[0] != limit || event[1]<2 || event[1]>57 || event[2]<0)
      return -8;
    entry = decision + event[1];
    if (entry == cancel) {
      outcome[i] = -2;
      ++attempt.no_tape;
      continue;
    }
    const Tick snap{limit, limit, limit, limit, 0};
    I live = min(want, event[2]);
"""
        + code[stop:]
    )
    return code.encode()


@lru_cache(maxsize=1)
def specialized():
    """Only add a contiguous input array, and verify its dimensions at both interfaces."""
    path = ROOT / "post_model.py"
    assert sha(path) == PIN
    text = path.read_text()
    for before, after in [
        ("    data = source()", "    data = signed_source()"),
        ("[ct.c_void_p] * 12", "[ct.c_void_p] * 13"),
        ("increment, result, d, r, f):", "increment, result, d, r, f, proof):"),
        (
            "    hit = penetration(seconds, k, s, limit, config.touch)",
            "    np.testing.assert_array_equal(proof[submitted,0],limit)\n    hit = proof[submitted,1]",
        ),
        (
            "    cap = np.floor(seconds[k[idx] + hit[idx], 4] * 0.01 / (limit[idx] * 0.0001 * STEP))",
            "    cap = proof[submitted[idx],2]",
        ),
        ("cost, start, stop, increment):", "cost, start, stop, increment, proof):"),
        (
            "            flags,\n        )",
            "            flags,\n            proof,\n        )",
        ),
        ('"diddiidddidi"', '"diddiidddidii"'),
        ("increment, flags, d, r, f)", "increment, flags, d, r, f, proof)"),
    ]:
        text = edit(text, before, after)
    CACHE.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        module = Path(folder) / "through_adapter.py"
        module.write_text(text)
        return runpy.run_path(str(module), init_globals={"signed_source": source})[
            "replay"
        ]


def run(book, seconds, y, cost, start, stop, raw, mode):
    z = flow_for(raw, book)
    proof = conditions(z, mode)
    assert proof.shape == (len(book.tickets), 3) and np.all(proof[:, 1] >= 2)
    result = specialized()(
        book, seconds, y, post_model.Posting(0.0), cost, start, stop, 100, proof
    )
    d, r, f, check, summary, outcome = result
    executed = outcome >= 2
    # Direct, independent bounds using raw units, not the C++ integer cap.
    col, divisor = MODES[mode]
    submitted = outcome >= -4
    expected = np.floor_divide(z[executed, col], divisor * 100000)
    np.testing.assert_array_equal(r.lots, np.minimum(r.want, expected))
    np.testing.assert_array_equal(
        (r.entry - r.minute * 60).to_numpy(), z[executed, 1] // 1000
    )
    assert (
        (r.entry_px * 1.0e4 - z[executed, 0]).abs().max() < 1.0e-6 if len(r) else True
    )
    assert submitted.sum() == summary["submitted"]
    summary["no_aggregate_same_second"] = int(
        (seconds[r.entry.to_numpy("i8"), 0] == 0).sum()
    )
    return result
