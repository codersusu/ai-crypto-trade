"""How often was there a trade under only one clock? Public feeds, fixed windows.

A = selected schedule, B = the two-second reference under the SAME clock.
Net basis-point sums are per-event diagnostics. The events overlap in time.
"""

from __future__ import annotations

import argparse
import gc
import numpy as np
import pandas as pd

from field import A, B, clock_fit, correction, data_view, read
from forward import SYMS, now
from live_timing import BEG, MINUTE, DIRECTIONS, as_received, eligible, inspect
from market import csv
from public_data import T, SRC, CACHE

CLOCKS = {"reported": None, "low": -1, "center": 0, "high": 1}
AB = ("same", "opposite")
A_ONLY = ("a_only_quiet", "a_only_unpriced")
B_ONLY = ("b_only_quiet", "b_only_unpriced")


def pieces(a, b, sample):
    both = sample & a["pair"] & b["pair"]
    same = both & (a["side"] == b["side"])
    own = sample & a["pair"] & ~b["pair"]
    ref = sample & ~a["pair"] & b["pair"]
    neither = sample & ~a["pair"] & ~b["pair"]
    masks = {
        "same": same,
        "opposite": both & ~same,
        "a_only_quiet": own & ~b["want"],
        "a_only_unpriced": own & b["want"],
        "b_only_quiet": ref & ~a["want"],
        "b_only_unpriced": ref & a["want"],
        "neither": neither,
    }
    assert np.array_equal(sum(masks.values(), np.zeros(len(sample), int)), sample)
    row = dict(eligible=sample.sum(), **{c: m.sum() for c, m in masks.items()})
    for side, state, names in (("a", a, A_ONLY), ("b", b, B_ONLY)):
        use = state["pair"] & sample
        row[side + "_n"] = use.sum()
        row[side + "_net"] = state["net"][use].sum()
        terms = []
        for field in AB + names:
            name = field + "_" + side + "_net" if field in AB else field + "_net"
            vals = state["net"][masks[field]]
            assert np.isfinite(vals).all()
            row[name] = vals.sum()
            terms.append(row[name])
        assert abs(sum(terms) - row[side + "_net"]) < 1e-6
    return row


def published(frame, stamp, grid, offset):
    """Use only the grid's minutes. Respect BOTH receipt and issue times."""
    t = frame[stamp].to_numpy(dtype="i8")
    use = (t >= grid[0] - MINUTE) & (t < grid[-1])
    i = (t[use] - (grid[0] - MINUTE)) // MINUTE
    z = frame.loc[use].copy()
    rx = z.recv.to_numpy() + offset[i]
    after = np.maximum(z.E.to_numpy(), t[use] if stamp == "T" else t[use] + MINUTE)
    z["recv"] = np.maximum(rx, after)
    return z


def known_for_size(x, grid, shift):
    """Keep the original local choice or exclude, never substitute a better one."""
    cut = grid - 1000
    z = x.sort_values("recv", kind="stable")
    j = z.recv.to_numpy().searchsorted(cut - shift, "right") - 1
    seen = (j >= 0) & (z.E.to_numpy()[j] <= cut)
    if "T" in z:
        seen &= z["T"].to_numpy()[j] <= cut
    return seen


def check_symbol(symbol, grid, clock, frames, inst):
    full = frames["book"].sort_values("recv", kind="stable")
    b = data_view(full)
    order = np.argsort(b["t"], kind="stable")
    stamps = b["t"][order]
    hours = grid // 3600000
    out = []
    for label, adj in CLOCKS.items():
        reported = adj is None
        offset, err = correction(clock, grid - (1000 if reported else 2000))
        guard = np.abs(offset) + err < 1000
        if reported:
            guard[:] = True
        else:
            offset = offset + adj * err
            guard &= known_for_size(frames["mark"], grid, offset)
            guard &= known_for_size(full, grid, offset)
        qty, ready, _ = eligible(grid, offset, frames["mark"], b, inst)
        allowed = ready & guard
        if reported:
            events = as_received(grid, offset, frames["bar"], frames["trade"])
        else:
            events = as_received(
                grid,
                np.zeros(len(grid)),
                published(frames["bar"], "open_ms", grid, offset),
                published(frames["trade"], "T", grid, offset),
            )
        for direction in DIRECTIONS:
            states = {
                name: inspect(
                    b, order, stamps, when + 100, allowed, qty, d[direction], 0.5
                )[1]
                for name, (when, d, _) in events.items()
            }
            for name, state in states.items():
                for h in np.unique(hours):
                    sample = hours == h
                    out.append(
                        dict(
                            symbol=symbol,
                            signal=direction,
                            clock=label,
                            policy=name,
                            hour_utc=pd.Timestamp(h * 3600, unit="s"),
                            expected=sample.sum(),
                            removed=(sample & ready & ~guard).sum(),
                            **pieces(state, states["two"], allowed & sample),
                        )
                    )
    return out


def run(pilot=False):
    stop = A + 125 * MINUTE if pilot else B
    if now() < stop + 15000:
        raise ValueError("wait for the bounded observation to finish")
    start = A + 10 * MINUTE if pilot else BEG
    folder = CACHE / "preview" if pilot else T
    spec = pd.read_csv(SRC / "filters.csv").set_index("symbol")
    clock = clock_fit(read("sync", stop))
    grid = np.arange(start, stop - 18 * MINUTE + 1, MINUTE)
    data = {k: read(k, stop) for k in ("bar", "mark", "trade", "book")}
    rows = []
    for s in SYMS:
        frame = {k: v[v.s == s] for k, v in data.items()}
        rows.extend(check_symbol(s, grid, clock, frame, spec.loc[s]))
        print(s, len(grid), "minutes", flush=True)
        del frame
        gc.collect()
    table = pd.DataFrame(rows)
    keys = ["symbol", "signal", "policy", "hour_utc"]
    primary = table[table.clock == "reported"].set_index(keys).sort_index()
    prior = pd.read_csv(folder / "timing_blocks.csv.gz")
    prior["hour_utc"] = pd.to_datetime(prior.hour_utc)
    other = prior.set_index(keys).sort_index()
    pd.testing.assert_index_equal(primary.index, other.index)
    for a, b in (
        (primary.a_n, other.priced),
        (primary.same, other.same),
        (primary.a_net, other.sum_net),
        (primary.same_a_net - primary.same_b_net, other.sum_difference),
        (primary.same + primary.opposite, other.both),
    ):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-6)
    csv(table, folder / "timing_guard.csv.gz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot", action="store_true")
    run(cli.parse_args().pilot)
