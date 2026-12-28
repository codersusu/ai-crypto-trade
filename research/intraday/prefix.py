"""Delete unseen data and prove that previously emitted signals and fills are unchanged.

Also compare randomly sampled features to direct minute-window calculations.
No trade performance is used to choose cutoff times or select symbols.
"""

import argparse
import gc
import numpy as np
import pandas as pd
from panel import CAL, calendar, panel, raw_bars
from archive import CACHE, TABLE
from signals import features, model, classes, oi_classes, ML_START, HORIZONS
from evaluate import OUT, periods
from replay import Account, signal

# Times include midnight, a boundary in a dislocation and a normal midday.
TESTS = [
    "2022-05-12 12:00",
    "2024-08-05 08:00",
    "2025-01-01 00:00",
    "2025-10-10 21:30",
    "2026-07-12 16:00",
]


def truncation(t, mode):
    """Last permitted underlying time in the final, partial UTC day."""
    ts = pd.Timestamp(t)
    _, r = calendar()
    d = CAL.get_loc(ts.normalize())
    minutes = ts.hour * 60 + ts.minute
    slot = d * 96 + minutes // 15
    s = r[d]
    views = {"flow": panel("flow", "c")}
    lag = {"main": 0, "oi": 10, "attribution": 5}[mode]
    # At midnight the last allowed 5m groups belong to the previous day.
    for j in np.arange(0, lag, 5):
        k = minutes - j - 5
        if k < 0:
            views["flow"][s - 1, k // 5] = np.nan
    views["flow"][s, max(minutes - lag, 0) // 5 :] = np.nan
    if mode == "main":
        views.update(premium=panel("premium", "c"), fund=panel("fund", "c"))
        views["premium"][s, minutes // 5 :] = np.nan
        f = views["fund"][s]
        time = np.arange(24)[None, :] * 3600000 + f[:, :, 1]
        f[time > (minutes - 15) * 60000] = np.nan
        views["fund"][s] = f
    if mode == "oi":
        views["oi"] = panel("oi", "c")
        t0 = (minutes - 10) // 5
        views["oi"][s, max(t0 + 1, 0) :] = np.nan
        if t0 < -1:
            views["oi"][s - 1, t0 + 1 :] = np.nan
    x = features(mode, days=d + 1, sources=views)
    count = 0
    diff = 0.0
    for k, a in x.items():
        ref = np.load(CACHE / ("x_" + k + ".npy"), mmap_mode="r")[: slot + 1]
        np.testing.assert_allclose(
            a[: slot + 1], ref, rtol=0, atol=1e-12, equal_nan=True
        )
        diff = max(diff, np.nanmax(np.abs(a[: slot + 1] - ref), initial=0))
        count += ref.size
    if mode == "main":
        pred = None
        if d >= ML_START:
            pred, _ = model(x)
            ref = np.load(CACHE / "prediction.npy", mmap_mode="r")[: slot + 1]
            np.testing.assert_array_equal(pred[: slot + 1], ref)
        liq = np.load(CACHE / "binance_liq.npy")[: (d + 1) * 96]
        liq[slot + 1 :] = np.nan
        out = classes(x, liq, pred)
    elif mode == "oi":
        out = oi_classes(x)
    else:
        z = np.load(CACHE / "iron_liq.npy")[: (d + 1) * 96]
        z[slot + 1 :] = np.nan
        ret = x["iron_ret"]
        follow = (np.abs(ret) >= 0.01) & (np.sign(ret) * z >= 100000)
        out = dict(IRON=np.where(follow, -np.sign(ret), 0))
    n = nonzero = 0
    for k, m in out.items():
        v = m[: slot + 1]
        y = np.load(CACHE / ("signal_" + k + ".npy"), mmap_mode="r")[: slot + 1]
        np.testing.assert_array_equal(v, y)
        n += v.size
        nonzero += np.count_nonzero(v)
    return dict(
        cutoff=t,
        mode=mode,
        features=count,
        feature_error=diff,
        rules=len(out),
        cells=n,
        nonzero=nonzero,
        signal_mismatch=0,
    )


def ledger_checks():
    """Compare every record with a replay that never sees the remaining tape.

    The shorter ledger reserves 255 minutes before its new end. Compare only
    the records before this reserve. All subsequent decision cells are blank.
    """
    dates = [
        ("whole", "2022-05-12 12:00"),
        ("validation", "2024-08-05 08:00"),
        ("late", "2025-03-17 17:00"),
        ("late", "2025-10-10 16:00"),
    ]
    for period, t in dates:
        ts = pd.Timestamp(t)
        d = CAL.get_loc(ts.normalize())
        minute = ts.hour * 60 + ts.minute
        cutoff = d * 1440 + minute
        assert minute < 1440 - 255 and minute % 60 == 0
        a = Account()
        cells = np.flatnonzero(a.info[:, 0] == d)
        for key, width in [("tape", 1), ("five", 5), ("mark", 5), ("fund", 60)]:
            view = panel({"tape": "minute", "five": "flow"}.get(key, key), "c")
            view[cells, minute // width :] = np.nan
            setattr(a, key, view)
        for name, hold in HORIZONS.items():
            first, _ = periods(name)[period]
            if first > d:
                continue
            sig = signal(name).copy()
            sig[cutoff // 15 :] = 0
            daily, new = a.run(sig, hold, first, d + 1, log=True)
            old = pd.read_parquet(OUT / f"ledger_{name}_{period}.parquet")
            q = old[old.minute < cutoff]
            v = new[new.minute < cutoff]
            np.testing.assert_array_equal(q.to_numpy(), v.to_numpy())
            base = pd.read_parquet(OUT / f"daily_{name}.parquet")
            reference = base.loc[base.period == period, "nav"].to_numpy()[: d - first]
            np.testing.assert_array_equal(daily.nav.values[:-1], reference)
            yield dict(
                cutoff=t,
                period=period,
                rule=name,
                records=len(v),
                previous_closes=len(reference),
                record_mismatch=0,
                nav_mismatch=0,
            )


def direct_minutes():
    # Draw independently from the lagged membership file, including both day
    # boundaries. Re-read archives without using the 5m signal flow panel.
    z, r = calendar()
    rng = np.random.default_rng(2601)
    sample = rng.choice(r.ravel(), size=160, replace=False)
    fields = ("r15", "r60", "r240", "v", "i15", "i60", "q15", "rv")
    published = {k: np.load(CACHE / f"x_{k}.npy", mmap_mode="r") for k in fields}
    counts = {k: 0 for k in fields}
    max_err = {k: 0.0 for k in fields}
    missing = 0
    for i in sample:
        rec = z.loc[i]
        source = []
        for j in (i - 2, i - 1, i):
            s = z.loc[j]
            if not source or source[-1][0] != s.month:
                source.append((s.month, raw_bars("m1", s.pair, s.month)[0]))
        months = dict(source)
        m = np.concatenate(
            [
                months[z.loc[j, "month"]][z.loc[j, "date"].day - 1]
                for j in (i - 2, i - 1, i)
            ]
        )
        for k in (0, 1, 16, 48, 95):
            end = 2880 + k * 15
            a = m[end - 97 * 15 : end]
            # Do not silently include windows containing a repaired or
            # suspended observation in this independent archive comparison.
            if (
                not np.isfinite(a).all()
                or not (a[:, 4].reshape(-1, 5).sum(1) > 0).all()
            ):
                missing += 1
                continue
            q = a[:, 5]
            buy = a[:, 8]
            c = a[:, 3]
            blocks = q.reshape(97, 15).sum(1)
            ends = c[14::15]
            vals = {f"r{n}": c[-1] / c[-1 - n] - 1 for n in (15, 60, 240)}
            vals.update(
                {f"i{n}": 2 * buy[-n:].sum() / q[-n:].sum() - 1 for n in (15, 60)}
            )
            vals.update(
                v=blocks[-1] / np.median(blocks[:-1]),
                q15=blocks[-1],
                rv=np.std(ends[1:] / ends[:-1] - 1, ddof=1),
            )
            for key, ref in vals.items():
                got = published[key][rec.day * 96 + k, rec["rank"] - 1]
                np.testing.assert_allclose(got, ref, rtol=1e-10, atol=2e-10)
                counts[key] += 1
                max_err[key] = max(max_err[key], abs(got - ref))
    for k in fields:
        yield dict(
            feature=k,
            attempted=len(sample) * 5,
            complete=counts[k],
            excluded=missing,
            max_abs_difference=max_err[k],
        )


def main(modes):
    if "minute" in modes:
        a = pd.DataFrame(direct_minutes())
        a.to_csv(TABLE / "window_check.csv", index=False)
        print(a.to_string(index=False), flush=True)
    for mode in ("main", "oi", "attribution"):
        if mode not in modes:
            continue
        rows = []
        for t in TESTS:
            if mode == "attribution" and pd.Timestamp(t) < pd.Timestamp("2025-05-25"):
                continue
            out = truncation(t, mode)
            print(out, flush=True)
            rows.append(out)
            gc.collect()
        pd.DataFrame(rows).to_csv(CACHE / f"prefix_{mode}.csv", index=False)
    if "ledger" in modes:
        a = pd.DataFrame(ledger_checks())
        a.to_csv(TABLE / "prefix_ledger.csv", index=False)
        print(a.sum(numeric_only=True), flush=True)
        f = pd.concat(
            [
                pd.read_csv(CACHE / f"prefix_{m}.csv")
                for m in ("main", "oi", "attribution")
            ]
        )
        f.to_csv(TABLE / "prefix.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "modes", nargs="+", choices=["main", "oi", "attribution", "minute", "ledger"]
    )
    main(p.parse_args().modes)
