"""Independent 50 USDT top-of-book benchmark at the planned signal clocks.

A snapshot with sufficient quoted depth is not a guaranteed fill. Subsets selected
on unobstructed exits are comparison samples only; no portfolio uses these data.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np
import pandas as pd
from archive import CACHE, SOURCE, TABLE
from book import snapshots, US
from external import book_sample
from panel import CAL, calendar, panel
from signals import HORIZONS
from replay import signal


def store_quote(job):
    day, sym, rank = job
    tag = f"{day:%Y-%m-%d}_{sym}"
    f = CACHE / "book" / (tag + "_book_ticker.csv.gz")
    when = day.value // 1000 + (120 + 900 * np.arange(96)) * US
    index = pd.read_csv(SOURCE / "book.csv").set_index("file")
    assert sha256(f.read_bytes()).hexdigest() == index.loc["book/" + f.name, "sha256"]
    out = f.with_name(tag + "_snapshot.npz")
    snap, good, n, delay = snapshots(f, when)
    np.savez(out, snap=snap, good=good, quotes=n)
    return n


def capture():
    total = 0
    with ProcessPoolExecutor(2) as pool:
        for i, n in enumerate(pool.map(store_quote, book_sample())):
            total += n
            if (i + 1) % 6 == 0:
                print(i + 1, total, flush=True)
    assert total == pd.read_csv(TABLE / "book_days.csv").quotes.sum()


def at_pair(day, sym, rank, row, selections, tape, fund, mark, folder=CACHE / "book"):
    tag = f"{day:%Y-%m-%d}_{sym}"
    f = folder / (tag + "_snapshot.npz")
    with np.load(f) as x:
        dec, arr = x["snap"][:2]
        good = x["good"][:2].all(0)
    q = pd.read_parquet(folder / (tag + ".parquet")).set_index(["slot", "side"])
    for name, hold, slot, side in selections:
        j = slot + hold // 15
        d = dict(rule=name, hold=hold, day=day, rank=rank, slot=slot, side=side)
        p = q.loc[(slot, side)]
        d.update(
            valid=bool(p.valid),
            rejected=bool(p.reject),
            queue=bool(p.queue),
            spread=p.spread_bp,
            min_entry_depth=bool(p.take_depth_ok),
            paired=j < 96,
            mark60=p.mark60_bp,
        )
        if j >= 96 or not (good[slot] and good[j]):
            yield d
            continue
        take = 3 if side == 1 else 1
        other = 4 - take
        ask = arr[slot, take]
        bid = arr[j, other]
        post = dec[slot, other]
        depth_in = arr[slot, take + 1]
        depth_out = arr[j, other + 1]
        i = slot * 15 + 2
        k = j * 15 + 2
        op0, v0, _, q0 = tape[row, i]
        op1, v1, _, q1 = tape[row, k]
        if not (q0 > 0 and q1 > 0):
            yield d
            continue
        a = max(side * op0, side * v0) * side
        b = min(side * op1, side * v1) * side
        fr = 0.0
        for h in range(i // 60 + 1, k // 60 + 1):
            r = fund[row, h, 0]
            if np.isfinite(r):
                assert mark[row, h * 12, 0] > 0
                fr -= side * r * mark[row, h * 12, 0]

        def result(start, end, rate_in, rate_out):
            return (
                1e4 * (side * (end - start) + fr) / start
                - rate_in
                - rate_out * end / start
            )

        # Depth measured after arrival is only used to label the estimation subset.
        ready = min(depth_in, depth_out) * ask >= 50
        d.update(
            compared=True,
            depth=ready,
            price_first=result(op0, op1, 0, 0),
            modeled=result(a, b, 12, 12),
            quote=result(ask, bid, 5, 5),
            mark_synthetic=result(post, bid, 2, 5)
            if depth_out * post >= 50 and not p.reject
            else np.nan,
        )
        yield d


def overview(y):
    log = []
    for (name, h), g in y.groupby(["rule", "hold"]):
        take = g[g.depth.eq(True)]
        best = g[g.valid]
        made = best[best.queue]
        missed = best[~best.queue & ~best.rejected]
        log.append(
            dict(
                rule=name,
                hold=h,
                attempts=len(g),
                days=g.day.nunique(),
                same_day=g.paired.sum(),
                entry_book=len(best),
                depth_entry=best.min_entry_depth.sum(),
                spread_bp=best.spread.mean(),
                post_reject=best.rejected.sum(),
                fill_proxy=len(made),
                maker_entry_frequency=len(made) / len(best) if len(best) else np.nan,
                mark60_fill_bp=made.mark60.mean(),
                mark60_miss_bp=missed.mark60.mean(),
                maker_exit_observed=made.mark_synthetic.count(),
                maker_taker_bp=made.mark_synthetic.mean(),
                missed_exit_observed=missed.mark_synthetic.count(),
                missed_hypothetical_bp=missed.mark_synthetic.mean(),
                both_quotes=g.compared.eq(True).sum(),
                depth_both=len(take),
                depth_days=take.day.nunique(),
                first_funded_bp=take.price_first.mean(),
                main_net_bp=take.modeled.mean(),
                inside_net_bp=take.quote.mean(),
                model_gap_bp=(take.quote - take.modeled).mean(),
                taker_loss_bp=(take.price_first - take.quote).mean(),
            )
        )
    return pd.DataFrame(log)


def apply():
    quotes = {k: signal(k) for k in HORIZONS}
    z, r = calendar()
    tape, fund, mark = panel("minute"), panel("fund"), panel("mark")
    out = []
    for day, sym, rank in book_sample():
        idx = CAL.get_loc(day)
        row = r[idx, rank - 1]
        assert z.pair.iloc[row] == sym
        choices = []
        for name, h in HORIZONS.items():
            sx = quotes[name][idx * 96 : (idx + 1) * 96, rank - 1]
            for t in np.flatnonzero(sx):
                choices.append((name, h, int(t), int(sx[t])))
        for t in range(96):
            for side in (-1, 1):
                for h in [15, 60, 240]:
                    choices.append(("grid", h, t, side))
        out.extend(at_pair(day, sym, rank, row, choices, tape, fund, mark))
    x = pd.DataFrame(out)
    g = overview(x)
    for name, h in HORIZONS.items():
        if not g.rule.eq(name).any():
            g.loc[len(g), ["rule", "hold", "attempts", "days"]] = [name, h, 0, 0]
    g.to_csv(TABLE / "bbo_comparison.csv", index=False, float_format="%.9g")
    print(
        g[
            [
                "rule",
                "hold",
                "attempts",
                "days",
                "depth_both",
                "main_net_bp",
                "inside_net_bp",
                "maker_taker_bp",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", action="store_true")
    args = p.parse_args()
    if args.capture:
        capture()
    else:
        apply()
