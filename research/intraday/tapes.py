"""Independent daily print evidence. Anomalies inform sensitivity, not new rules."""

import hashlib
import zipfile
import numpy as np
import pandas as pd

from archive import CACHE, TABLE, URL, get, location, write_raw
from external import manifest
from panel import raw_bars

CASES = [
    ("ALPACA", "2025-04-24"),
    ("ETH", "2024-10-28"),
    ("LINK", "2025-01-14"),
    ("SUI", "2025-10-10"),
    ("LUNA", "2022-05-12"),
    ("XRP", "2021-05-19"),
    ("SOL", "2022-11-09"),
    ("DOGE", "2023-12-16"),
    ("AVAX", "2024-08-05"),
    ("ADA", "2026-02-01"),
]


def daily(sym, d, kind, log):
    if kind == "mark1":
        path, url = location("mark1", d, sym)
    else:
        fn = f"{sym}-trades-{d}.zip"
        path = CACHE / "prints" / fn
        url = URL + f"daily/trades/{sym}/" + fn
    if not path.exists():
        write_raw(path, get(url, wait=180))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cp = path.with_suffix(".CHECKSUM")
    if not cp.exists():
        write_raw(cp, get(url + ".CHECKSUM"))
    assert digest == cp.read_text().split()[0]
    log.append([str(path.relative_to(CACHE)), digest, path.stat().st_size, url])
    return path


def aggregate(path, day):
    q = np.zeros(1440)
    vol = q.copy()
    buy = q.copy()
    n = q.copy()
    op = np.full(1440, np.nan)
    last = -1
    gaps = 0
    start = pd.Timestamp(day).value // 10**6
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as src:
            header = not src.readline()[:1].isdigit()
    for c in pd.read_csv(
        path,
        compression="zip",
        header=None,
        skiprows=int(header),
        usecols=range(6),
        chunksize=180000,
    ):
        idx, price, qty, val, ts, maker = [c[i].values for i in range(6)]
        assert maker.dtype == bool
        if last >= 0:
            gaps += int(last + 1 != idx[0])
        last = idx[-1]
        gaps += int((np.diff(idx) != 1).sum())
        minute = (ts - start) // 60000
        assert np.all((minute >= 0) & (minute < 1440))
        loc = np.r_[0, np.flatnonzero(minute[1:] != minute[:-1]) + 1]
        loc = loc[np.isnan(op[minute[loc]])]
        op[minute[loc]] = price[loc]
        n += np.bincount(minute, minlength=1440)
        q += np.bincount(minute, val, minlength=1440)
        vol += np.bincount(minute, qty, minlength=1440)
        buy += np.bincount(minute, val * (~maker), minlength=1440)
    return n, q, vol, buy, op, gaps


def witness(sym, d, log):
    path = daily(sym, d, "trades", log)
    n, q, vol, buy, op, gaps = aggregate(path, d)
    monthly, _ = raw_bars("m1", sym, d[:7])
    k = monthly[int(d[-2:]) - 1]
    direct = daily(sym, d, "mark1", log)
    with zipfile.ZipFile(direct) as f:
        header = not f.open(f.namelist()[0]).readline()[:1].isdigit()
    m = pd.read_csv(
        direct, compression="zip", header=None, skiprows=int(header), usecols=range(5)
    )
    m.index = (m[0] - pd.Timestamp(d).value // 1000000) // 60000
    m = m.reindex(range(1440))
    diffs = ~np.isclose(
        np.nan_to_num(k[:, [6, 5, 4, 8]]),
        np.stack([n, q, vol, buy], 1),
        rtol=1e-7,
        atol=1e-5,
    )
    print(sym, d, int(n.sum()), gaps, int(diffs.any(1).sum()), flush=True)
    stats = dict(
        symbol=sym,
        day=d,
        trades=int(n.sum()),
        id_gaps=gaps,
        extra_vs_bars=int(n.sum() - np.nansum(k[:, 6])),
        missing_minute=int(np.isnan(k[:, 0]).sum()),
        count_diff=int(diffs[:, 0].sum()),
        quote_diff=int(diffs[:, 1].sum()),
        volume_diff=int(diffs[:, 2].sum()),
        buy_diff=int(diffs[:, 3].sum()),
        diff_minutes=int(diffs.any(1).sum()),
        mark_minutes=len(m.dropna()),
        tape_quote=q.sum(),
        bars_quote=np.nansum(k[:, 5]),
    )
    if sym == "ALPACAUSDT":
        # Published 04:00:05.257 UTC. First full minute after release + 5m.
        ix = np.array([246, 306])
        a = min(op[ix[0]], q[ix[0]] / vol[ix[0]])
        b = max(op[ix[1]], q[ix[1]] / vol[ix[1]])
        close_cost = 0.0012 * (1 + b / a)
        stats.update(
            open_trade=op[ix[0]],
            exit_trade=op[ix[1]],
            entry_reference=a,
            exit_reference=b,
            raw_short=1 - op[ix[1]] / op[ix[0]],
            postcost_ex_fund=1 - b / a - close_cost,
            max_mark=m.loc[ix[0] : ix[1], 2].max(),
            mark_jump=m.loc[ix[0] : ix[1], 2].max() / a - 1,
            entry_exit_diffs=int(diffs[ix].any(1).sum()),
        )
    return stats


def main():
    log = []
    rows = []
    for symbol, d in CASES:
        rows.append(witness(symbol + "USDT", d, log))
        pd.DataFrame(rows).to_csv(
            TABLE / "prints.csv", index=False, float_format="%.10g"
        )
    manifest("prints", log)


if __name__ == "__main__":
    main()
