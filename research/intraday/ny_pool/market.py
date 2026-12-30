"""Export just the intervals that may be needed after a qualifying signal.
Independent of all portfolio outcomes. Adjacent exit minutes support partial fills.
"""

import numpy as np
import pandas as pd

from base import HOURS, OUT, SRC, opens, save
from choose import independent


def build(a=None, name="market", buy=None):
    from extract import IR, bars, tape

    if a is None:
        x = opens()
        ids = independent(x)
        a = x.loc[ids]
    else:
        ids = a.oid.to_numpy()
    r = a.row.to_numpy()
    t = a.t.to_numpy()
    step = a.step.to_numpy()
    assert np.isfinite(step).all()
    if name == "market":
        assert a.allowed.all()
    m, _ = tape()
    med = np.load(IR / "cache/direct.npy", mmap_mode="r")
    mr = bars.panel("mark")
    funding = bars.panel("fund")
    c5 = bars.panel("conflict")
    terminal = a.terminal.to_numpy()
    assert np.all((terminal > 0) & (terminal % 5 == 0) | (terminal == 9999))
    forced = np.flatnonzero(terminal < 540)
    end_px = np.zeros(len(ids))
    end_px[forced] = mr[r[forced], (t[forced] + terminal[forced]) // 5 - 1, bars.MC]
    assert (end_px[forced] > 0).all()
    # Sizing the file is separate from sizing the position. Keep sufficient
    # bars for an order up to 100k or the whole entry capacity, if smaller.
    # The engine fails if any exit is truncated instead of using a later price.
    q = []
    counts = []
    lag = np.array([1, 6])
    tick = step[:, None]
    nominal = np.ceil(1.0e5 / (tick * a.close.to_numpy()[:, None]))
    info, _ = bars.calendar()
    iid = info.id.to_numpy()
    days = info.day.to_numpy()

    def quotes(index, horizon, length):
        minute = t[index, None] + horizon * 60 + np.arange(length)
        row = r[index, None] + minute // 1440
        actual = np.minimum(row, len(m) - 1)
        available = (iid[actual] == iid[r[index, None]]) & (
            days[actual] == days[r[index, None]] + minute // 1440
        )
        s = m[actual, minute % 1440][:, :, [bars.OPEN, bars.VWAP, bars.VOLUME]]
        if buy is not None and horizon > 0:
            # First attempt still uses the previous full volume and the
            # actual tape. For retries, both minutes are on the exit side.
            b = buy[actual[:, 1:], minute[:, 1:] % 1440]
            prev = s[:, 1:, 2]
            usd = prev * s[:, 1:, 1]
            selling = a.ret.to_numpy()[index, None] > 0
            qty = np.where(selling, prev - b[:, :, 0], b[:, :, 0])
            turnover = np.where(selling, usd - b[:, :, 1], b[:, :, 1])
            ok = (
                np.isfinite(qty + turnover)
                & (qty > 1.0e-9)
                & (turnover > 0)
                & (prev >= qty - 1.0e-7)
            )
            s[:, 1:, 2] = np.where(ok, qty, 0.0)
            s[:, 1:, 1] = np.divide(turnover, qty, out=np.zeros_like(qty), where=ok)
        s[~available] = 0.0
        s[~np.isfinite(s)] = 0.0
        assert (s >= 0).all()
        return s, available

    def need(ix, v):
        sizes = np.full(len(ix), 7)
        for part in (0.001, 0.01):
            if part == 0.001:
                ask = np.minimum(entry[ix][:, lag - 1], entry[ix][:, lag])
                cap = np.minimum(v[:, :-1], v[:, 1:])
            else:
                ask = entry[ix][:, lag]
                cap = v[:, 1:]
            qty = np.minimum(np.floor(ask * part / tick[ix] + 1.0e-10), nominal[ix])
            for j, delay in enumerate(lag):
                room = np.floor(cap[:, delay - 1 :] * part / tick[ix] + 1.0e-10)
                minutes = (room.cumsum(axis=1) < qty[:, j, None]).sum(1)
                sizes = np.maximum(sizes, minutes + delay + 1)
        if name in ("tape_market", "direction_market"):
            # Worst-case first exit minute is empty, the entry is prior-volume capped.
            ask = np.minimum(
                np.floor(entry[ix, 0] * 0.001 / step[ix] + 1.0e-10), nominal[ix, 0]
            )
            room = np.floor(
                np.minimum(v[:, 1:-1], v[:, 2:]) * 0.001 / tick[ix] + 1.0e-10
            )
            n = (room.cumsum(axis=1) < ask[:, None]).sum(1)
            sizes = np.maximum(sizes, n + 3)
        return sizes

    ix = np.arange(len(ids))
    for h in (0, *HOURS):
        s, valid = quotes(ix, h, 7 if h == 0 else 60)
        assert valid.all()
        if h == 0:
            entry = s[:, :, 2]
            sizes = np.full(len(ix), 7)
        else:
            sizes = need(ix, s[:, :, 2])
            sizes[terminal <= h * 60] = 7
        extra = np.flatnonzero(sizes > 60)
        if len(extra):
            longer, ok = quotes(extra, h, 1380 - 60 * h)
            sizes[extra] = need(extra, longer[:, :, 2])
            sizes[extra] = np.minimum(sizes[extra], ok.sum(1))
            assert (sizes[extra] <= longer.shape[1]).all()
        offsets = np.r_[0, np.cumsum(sizes)]
        window = np.empty((offsets[-1], 3))
        idx, j = np.where(np.arange(s.shape[1]) < sizes[:, None])
        window[offsets[idx] + j] = s[idx, j]
        if len(extra):
            j, k = np.where(np.arange(longer.shape[1]) < sizes[extra, None])
            window[offsets[extra[j]] + k] = longer[j, k]
        counts.append(sizes)
        q.append(window)
        print("window", h, len(window), "extended", len(extra), "longest", sizes.max())
    nh = np.maximum.reduce(
        [(h * 60 + size + 59) // 60 for h, size in zip((0, *HOURS), counts)]
    )
    assert nh.min() >= 9
    off = np.r_[0, np.cumsum(nh)]
    jj, kk = np.where(np.arange(nh.max()) < nh[:, None])
    hr = t[jj] // 60 + kk
    rows = r[jj] + hr // 24
    assert (iid[rows] == iid[r[jj]]).all() and (
        days[rows] == days[r[jj]] + hr // 24
    ).all()
    hr %= 24
    wh = hr[:, None] * 12 + np.arange(12)
    risk = mr[rows[:, None], wh][:, :, [bars.ML, bars.MH]].reshape(-1, 2)
    missing = np.flatnonzero(~np.isfinite(risk).all(1))
    if len(missing):
        assert name != "market"
        flow = bars.panel("flow")
        for idx in missing:
            rr, mm = rows[idx // 12], wh[idx // 12, idx % 12]
            risk[idx] = flow[rr, mm, [bars.LOW, bars.HIGH]]
        print("mark windows proxied by observed extremes", len(missing))
    assert np.isfinite(risk).all() and (risk > 0).all()
    assert (risk[:, 0] <= risk[:, 1]).all()
    units = np.rint(risk * 1e8).astype("<i8")
    assert np.max(abs(risk - units / 1e8)) < 1e-10
    marks = np.diff(units, axis=0, prepend=0)
    f = funding[rows, hr]
    mp = med[rows, hr]
    mb = mr[rows, hr * 12]
    direct = mp > 0
    px = np.where(direct, mp, mb[:, 0])
    err = np.where(direct, 0.0, np.maximum(abs(mb[:, 1] - px), abs(mb[:, 2] - px)))
    event = np.isfinite(f[:, 0]) & (kk > 0)
    assert np.all(np.isfinite(px[event])) and np.all(f[:, 1][event] < 60000)
    settlement = np.column_stack([f[:, 0], f[:, 1], px, ~direct, err, event])
    settlement[~event] = 0.0
    conflict = c5[rows[:, None], wh].ravel()
    data = dict(
        oid=ids,
        marks=marks,
        fund=settlement,
        terminal_px=end_px,
        conflict=conflict,
        hour_ptr=off,
        offsets=np.r_[0, np.cumsum(np.concatenate(counts))].astype("<i8"),
        quotes=np.concatenate(q),
    )
    print(
        "qualified/terminals/settlements/conflicts",
        len(r),
        len(forced),
        int(event.sum()),
        int((conflict != 0).sum()),
    )
    np.savez_compressed(SRC / (name + ".npz"), **data)
    if name != "market":
        return
    audit = []
    for h in (0, *HOURS):
        for lag1 in lag:
            tt = t + 60 * h + lag1
            ch = c5[r, tt // 5]
            bar = m[r, tt]
            audit.append(
                dict(
                    hours=h,
                    delay=lag1,
                    windows=len(r),
                    bad=int((ch == 1).sum()),
                    absent=int((ch < 0).sum()),
                    empty=int((~(bar[:, 3] > 0)).sum()),
                    before_terminal_empty=int(
                        ((~(bar[:, 3] > 0)) & (60 * h + lag1 < terminal)).sum()
                    ),
                    mark_missing=int((~np.isfinite(mr[r, tt // 5, 0])).sum()),
                )
            )
    save(pd.DataFrame(audit), OUT / "execution_quality.csv")


if __name__ == "__main__":
    build()
