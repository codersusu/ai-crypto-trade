"""Independent feature oracle: scalar calculations on strictly truncated inputs.

Public archive repair or vendor history revisions may remain invisible here.
The test checks information time as labelled, not actual historical receipt.
"""

from datetime import datetime, date, time, timedelta, timezone
from zoneinfo import ZoneInfo
from math import fsum, sqrt, log
from functools import lru_cache
import numpy as np
import pandas as pd
from common import NY, CACHE, MAJORS, SIDE, csv, ms, minute
from sim import Market, when
from ridge import load
from features import M2, F
from vision import minute_frame

ZONE = ZoneInfo(NY)
NAN = float("nan")


def cal(day, hour=10, m=0):
    return datetime.combine(day, time(hour, m), tzinfo=ZONE).astimezone(timezone.utc)


def safe(x, y):
    return x / y if y > 0 else NAN


def directional(b):
    amount = fsum(b["q"])
    return 2 * safe(fsum(b["Q"]), amount) - 1


def cut(data, end, n):
    return {col: v[end - n : end] for col, v in data.items()}


def eff(prices):
    return safe(abs(prices[-1] - prices[0]), sum(abs(prices[1:] - prices[:-1])))


def rms(c):
    return sqrt(fsum(log(b / a) ** 2 for a, b in zip(c, c[1:])))


def read(asset, source, field):
    v = pd.read_parquet(CACHE / (source + "_" + asset + ".parquet"))
    return dict(zip(v.start, v[field], strict=True))


class Independent:
    def __init__(self):
        self.m = Market("gaps")
        self.v = {s: read(s, "coinbase", "volume") for s in MAJORS}
        self.cb = {s: read(s, "coinbase", "close") for s in MAJORS}
        self.vol = {s: read(s, "dvol", "close") for s in MAJORS}
        self.oi = {s: read(s, "oi", "oi") for s in MAJORS}
        self.aux = {s: minute_frame(s)["c"].values for s in SIDE}
        self.macro = {}
        for name in ("NASDAQ100", "VIXCLS"):
            a = pd.read_csv(
                CACHE / (name + ".csv"), index_col=0, na_values="."
            ).dropna()
            self.macro[name] = a[name]
        self.last = []

    @lru_cache(maxsize=None)
    def session(self, s, day, complete):
        t = cal(day)
        a = minute(t)
        x = self.m.bars[s]
        vv = self.v[s]
        amount = fsum(x["q"][a - 30 : a])
        volatility = rms(x["c"][a - 1441 : a : 5])
        opened = vv.get(ms(t) - 1800000, NAN) + vv.get(ms(t) - 900000, NAN)
        if not complete:
            return amount, volatility, opened, NAN

        def volume(start, n):
            return fsum(
                vv.get(ms(cal(day, start // 60, start % 60)) + 900000 * k, NAN)
                for k in range(n)
            )

        us = volume(570, 26)
        whole = volume(0, 96)
        return amount, volatility, opened, safe(us, whole)

    def past(self, r):
        date0 = date.fromisoformat(r.date)
        t = r.t
        s = r.asset
        u = r.side
        assert when(t) == ms(cal(date0)) == r.decision_ms
        other = "BTC" if s == "ETH" else "ETH"
        p = self.m.bars[s]
        c = p["c"][:t]
        o = self.m.bars[other]["c"][:t]
        d = date0
        history = []
        while len(history) < 120:
            d -= timedelta(days=1)
            if d.weekday() < 5:
                history.append(self.session(s, d, True))
        values = np.array(history)
        amount, rv, qty, _ = self.session(s, date0, False)
        rate = self.rate(s, t)
        vix = self.macro["VIXCLS"].loc[: r.date]
        nd = self.macro["NASDAQ100"].loc[: r.date]
        va = vix[vix.index < r.date]
        na = nd[nd.index < r.date]
        assert va.index[-2] == r.vix_date and na.index[-2] == r.nasdaq_date
        assert len(c) == t and when(t - 1) < r.decision_ms
        prev = fsum(self.last[-40:]) / 40 if len(self.last) >= 40 else NAN
        return [
            float(s == "ETH"),
            u,
            abs(c[-1] / c[-31] - 1),
            u * (o[-1] / o[-31] - 1),
            amount / np.median(values[:20, 0]),
            u * directional(cut(p, t, 30)),
            rv,
            rv / np.median(values[:60, 1]),
            u * (c[-1] / c[-1441] - 1),
            u * (c[-1] / c[-10081] - 1),
            u * rate,
            prev,
            np.nanmean(values[:20, 3]) - np.nanmean(values[20:, 3]),
            qty / np.nanmedian(values[:20, 2]),
            self.interest(s, t),
            va.iloc[-2],
            u * (na.iloc[-2] / na.iloc[-3] - 1),
        ]

    def rate(self, s, t):
        data = self.m.fund[s]
        return data["rate"][data["ms"] < when(t)][-1]

    def interest(self, s, t):
        end = (when(t) - 900000) // 300000 * 300000
        return safe(self.oi[s].get(end, NAN), self.oi[s].get(end - 1800000, NAN)) - 1

    def snap(self, r, t):
        cutoff = when(t) - 900000
        s = r.asset
        u = r.side
        iv_tick = cutoff // 3600000 * 3600000 - 3600000
        iv = self.vol[s].get(iv_tick, NAN)
        cb_end = cutoff // 900000 * 900000
        assert iv_tick + 3600000 <= cutoff and cb_end <= cutoff
        vols = [self.v[s].get(cb_end - i * 900000, NAN) for i in range(1, 99)]
        value = (
            safe(
                self.cb[s].get(cb_end - 900000, NAN),
                self.cb[s].get(cb_end - 2700000, NAN),
            )
            - 1
        )
        ret = []
        for c in self.aux.values():
            a = c[:t]
            if np.isfinite(a[-1] + a[-31]):
                ret.append(u * (a[-1] / a[-31] - 1))
        trade = cut(self.m.bars[s], t, 1470)
        spot = cut(self.m.spot[s], t, 1470)

        def period(x):
            return cut(x, len(x["q"]), 30)

        def frac(x):
            return safe(48 * fsum(x["q"][-30:]), fsum(x["q"][:-30]))

        basis = spot["c"][-1] / spot["c"][-31] - trade["c"][-1] / trade["c"][-31]
        return [
            iv,
            np.mean(ret),
            np.mean(np.array(ret) > 0),
            u * directional(period(trade)),
            u * directional(period(spot)),
            frac(trade),
            frac(spot),
            u * basis,
            self.interest(s, t),
            u * value,
            safe(48 * sum(vols[:2]), fsum(vols[2:])),
            u * self.rate(s, t),
        ]

    def exit(self, r, opening):
        t = r.t
        s = r.asset
        u = r.side
        initial = self.snap(r, t)
        judge = t + 241
        assert when(judge) == r.judge_ms
        at4 = self.snap(r, judge)
        p = self.m.bars[s]
        a = p["c"][:t]
        hi = max(p["h"][t - 30 : t])
        lo = min(p["l"][t - 30 : t])
        pos = safe(a[-1] - lo if u > 0 else hi - a[-1], hi - lo)
        rv30 = np.median(
            [
                self.session(s, date.fromisoformat(r.date) - timedelta(days=k), False)[
                    1
                ]
                for k in range(1, 31)
            ]
        )
        static = opening[:4] + [
            opening[6],
            opening[6] / rv30,
            pos,
            eff(a[-31:]),
            opening[9],
            eff(np.log(a[-1441::60])),
            u * (a[-31] / a[-91] - 1),
            u * (a[-31] / a[-1471] - 1),
        ]
        other = "BTC" if s == "ETH" else "ETH"
        q = cut(p, judge, 240)
        b = cut(self.m.spot[s], judge, 240)
        z = cut(self.m.bars[other], judge, 240)
        start = q["o"][0]
        cc = q["c"]
        now = cc[-1]
        high = max(q["h"])
        low = min(q["l"])
        fav, adv = sorted([u * (high / start - 1), u * (low / start - 1)], reverse=True)
        avg = fsum(q["q"]) / fsum(q["v"])

        def flow(x):
            if min(x["q"]) <= 0:
                return NAN
            return u * directional(x)

        hold = [
            rms(np.r_[start, cc]),
            (high - low) / start,
            u * (now / start - 1),
            fav,
            fav - u * (now / start - 1),
            adv,
            u * (now / cc[-31] - 1),
            u * (now / avg - 1),
            u * (z["c"][-1] / z["o"][0] - 1),
            u * (z["c"][-1] / z["c"][-31] - 1),
            flow(b),
            flow(q),
        ]
        return initial + at4 + static + hold


def main():
    monitor = Independent()
    x, y = load()
    confirmed = []
    vector = []
    delta = []
    for r, lab in zip(x.itertuples(), y.itertuples(), strict=True):
        assert (r.date, r.t) == (lab.date, lab.t)
        assert not confirmed or max(confirmed) < r.decision_ms
        assert r.judge_ms <= lab.exit_ms_early < lab.exit_ms_8
        a = monitor.past(r)
        b = monitor.exit(r, a)
        vector.append(a + b)
        delta.append(
            dict(
                date=r.date,
                asset=r.asset,
                side=r.side,
                decision=r.decision_ms,
                exit_decision=r.judge_ms,
                last_label=max(confirmed) if confirmed else np.nan,
                history=min(40, len(confirmed)),
                last_closed_bar=when(r.t),
                cb_m2_ms=r.cb20_end,
                oi_buffer=(r.decision_ms - r.at_oi_ms) // 60000,
                first_f_rate=r.at_rate_ms,
                second_f_rate=r.four_rate_ms,
                fund_history_valid=r.at_rate_ms < r.decision_ms
                and r.four_rate_ms < r.judge_ms,
            )
        )
        assert np.isfinite(lab.net_bp_4)
        monitor.last.append(lab.net_bp_4)
        confirmed.append(lab.exit_ms_4)
    names = M2 + F
    oracle = np.asarray(vector)
    check = x[names].to_numpy(dtype=float)
    results = []
    for i, k in enumerate(names):
        gap = np.abs(oracle[:, i] - check[:, i])
        data = dict(
            model="M2" if i < len(M2) else "F",
            name=k,
            n=len(x),
            missing=np.isnan(check[:, i]).sum(),
            absent_diff=(np.isnan(oracle[:, i]) != np.isnan(check[:, i])).sum(),
            max_error=np.nanmax(gap),
            worst=x.date.iloc[np.nanargmax(gap)],
        )
        if data["max_error"] > 1e-8 or data["absent_diff"]:
            print(data, flush=True)
        results.append(data)
    np.testing.assert_allclose(oracle, check, equal_nan=True, rtol=1e-9, atol=1e-8)
    csv(results, "feature_oracle.csv")
    csv(delta, "asof.csv.gz")
    print("cells", oracle.size, "max", np.nanmax(np.abs(oracle - check)))


if __name__ == "__main__":
    main()
