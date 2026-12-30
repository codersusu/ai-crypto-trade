"""Signal panel with rejected days, independent UTC clock and exchange calendar."""

import numpy as np
import pandas as pd
import exchange_calendars as xc
from common import NY, START, WARM, DEC, MAJORS, T, ms, csv
from vision import minute_frame

WINDOWS = {
    "early": ("2021-01-01", "2025-01-01"),
    "late": ("2025-01-01", "2026-12-01"),
    "all": ("2021-01-01", "2026-12-01"),
    "test": ("2023-01-01", "2026-12-01"),
    "test_early": ("2023-01-01", "2025-01-01"),
    "dec": ("2026-12-01", "2026-12-29"),
}


def within(x, span):
    a, b = WINDOWS[span] if isinstance(span, str) else span
    return (x.date >= a) & (x.date < b)


def calendar(start=WARM, stop=DEC):
    dates = pd.date_range(
        start.tz_localize(None), stop.tz_localize(None), inclusive="left"
    )
    clock = (dates + pd.Timedelta(hours=10)).tz_localize(NY).tz_convert("UTC")
    cal = xc.get_calendar("XNYS", start="2020-01-01", end="2026-12-31")
    frame = pd.DataFrame(
        dict(
            date=dates.strftime("%Y-%m-%d"),
            weekday=dates.weekday < 5,
            xnys=dates.isin(cal.sessions),
            time_utc=clock,
            t=(clock.as_unit("ms").asi8 - ms(WARM)) // 60000,
        )
    )
    return frame


def direction(rb, re, valid_b, valid_e, threshold=0.006, require_both=True):
    btc = np.where(valid_b, np.abs(rb), -1)
    eth = np.where(valid_e, np.abs(re), -1)
    pick = np.where(btc >= eth, "BTC", "ETH")
    mag = np.where(pick == "BTC", rb, re)
    valid = np.maximum(btc, eth) >= threshold
    if require_both:
        valid &= valid_b & valid_e
    valid &= np.isfinite(mag) & (mag != 0)
    return pick, mag, valid


def select(base, threshold=0.006, require_both=True):
    d = base.copy()
    pick, mag, ok = direction(
        d.BTC_ret, d.ETH_ret, d.BTC_valid, d.ETH_valid, threshold, require_both
    )
    d["asset"] = pick
    d["r"] = mag
    d["side"] = np.nan_to_num(np.sign(mag)).astype("i8")
    d["price"] = np.where(pick == "BTC", d.BTC_close, d.ETH_close)
    d["signal"] = d.weekday & ok
    return d


def panel(c=None, prices=None, look=30):
    d = calendar() if c is None else c.copy()
    t = d.t.to_numpy()
    for s in MAJORS:
        x = minute_frame(s) if prices is None else prices[s]
        z = x["c"].to_numpy()
        v = x["v"].to_numpy()[t[:, None] - np.arange(1, max(35, look + 1) + 1)]
        d[s + "_start"] = z[t - look - 1]
        d[s + "_close"] = z[t - 1]
        d[s + "_ret"] = z[t - 1] / z[t - look - 1] - 1
        d[s + "_bars"] = (np.isfinite(v) & (v > 0)).sum(axis=1)
        d[s + "_valid"] = (d[s + "_bars"] == v.shape[1]) & np.isfinite(d[s + "_ret"])
    return select(d)


def raw():
    x = pd.read_csv(T / "calendar.csv.gz", float_precision="round_trip")
    return x[x.signal & (x.date >= str(START.date()))].reset_index(drop=True)


if __name__ == "__main__":
    d = panel()
    csv(d, "calendar.csv.gz")
    n = raw()
    for name in WINDOWS:
        u = n[within(n, name)]
        print(
            name,
            len(u),
            u.groupby(["asset", "side"]).size().to_dict(),
            "holiday",
            int((~u.xnys).sum()),
        )
    print(
        "failed windows",
        d.loc[
            d.weekday & (~d.BTC_valid | ~d.ETH_valid) & (d.date >= "2021"),
            ["date", "BTC_bars", "ETH_bars"],
        ].to_string(index=False)[:500],
    )
    print(n[within(n, "dec")][["date", "asset", "r"]].to_string(index=False))
