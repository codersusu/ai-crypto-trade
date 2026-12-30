"""Reconcile the known December interval on three separate perpetual markets.

UTC integer-minute index shared with the long history. Gate five-minute bars
are only observed at their close. Never copy a later price to an earlier signal.
"""

import json
import numpy as np
import pandas as pd
from common import MAJORS, SRC, WARM, DEC, minute, ms
from sim import Market, MARK_OFFSET, when
from tape_price import Participation
from vision import COLUMNS
from venue_sources import DIR, DAYS
from venue_trades import chunks, kind_name, dates, TIMES
from venue_windows import keys, names, preliminary
from venue_warm import HISTORY

FEES = {"okx": 5.0, "gate": 7.5, "bitget": 6.0}
ORIGIN = ms(WARM)
DAY = 86400000


def pos(time_ms):
    return (time_ms - ORIGIN) // 60000


def dense(offset=0):
    # The array prefix is never indexed before the actual warmup. Reserve
    # virtual memory but touch only the last 4 months for these three markets.
    y = np.zeros(minute(DEC) - offset)
    y[pos(HISTORY) - offset - 1500 :] = np.nan
    return y


def missing_windows(venue):
    return [k for k in keys(venue) if not names(k)[0].exists()]


def secondary():
    for v in preliminary().query("signal").itertuples():
        s = "BTC" if v.asset == "ETH" else "ETH"
        for a, b in [(1, 2), (210, 211), (240, 241)]:
            yield ("gate", s, False, v.date, a, b)


def staged(venue, s):
    if venue == "okx":
        return []
    k = [row for row in keys(venue) if row[1] == s]
    if venue == "gate":
        k.extend(r for r in secondary() if r[1] == s)
    return k


def opening(m):
    # No downstream labels or market outside the two assets are used here.
    rows = []
    for d in DAYS:
        t = pos(ms(d) + 54000000)
        item = dict(
            date=d,
            t=t,
            weekday=True,
            time_utc=pd.Timestamp(when(t), unit="ms", tz="UTC"),
        )
        for s in MAJORS:
            p = m.bars[s]
            w = p["v"][t - 35 : t]
            observed = int((np.isfinite(w) & (w > 0)).sum())
            item[s + "_start"] = p["c"][t - 31]
            item[s + "_close"] = p["c"][t - 1]
            item[s + "_ret"] = p["c"][t - 1] / p["c"][t - 31] - 1
            item[s + "_bars"] = observed
            item[s + "_valid"] = observed == 35
        rows.append(item)
    from opportunities import select

    return select(pd.DataFrame(rows))


def read_bars(venue, s, kind):
    return pd.read_parquet(DIR / f"{venue}_{s}_{kind}.parquet")


def read_csv(venue, s, name):
    return pd.read_csv(SRC / f"{venue}_{s}_{name}.csv.gz", float_precision="round_trip")


def rules(venue, s):
    z = json.loads((SRC / f"{venue}_{s}_contract.json").read_bytes())
    if venue == "okx":
        return float(z["lotSz"]) * float(z["ctVal"]), 0.0
    if venue == "gate":
        return float(z["order_size_min"]) * float(z["quanto_multiplier"]), 0.0
    return float(z["sizeMultiplier"]), float(z["minTradeUSDT"])


def inject(b, first, part):
    for i, k in enumerate(COLUMNS):
        if k in b:
            b[k][first : first + len(part)] = part[: len(b[k]) - first, i]


class Venue(Participation, Market):
    def __init__(self, venue, bitget_dump=False, gate_q="q"):
        self.mode = venue
        self.reset()
        self.bars = {}
        self.mark = {}
        self.spot = {}
        self.fund = {}
        self.oi = {}
        self.bounds = {}
        self.contracts = {s: rules(venue, s) for s in MAJORS}
        self.tape_quality = []
        self.retries = []
        for s in MAJORS:
            self.bytime[s] = {}
            bars = {k: dense() for k in COLUMNS}
            spot = {k: dense() for k in ["c", "q", "v", "V", "Q"]}
            warm = read_bars(venue, s, "5m")
            i = pos(warm.ms.to_numpy())
            assert (np.diff(i) == 5).all()
            bq = warm.q.to_numpy().copy()
            if venue == "gate" and gate_q in ("l", "h"):
                bq = np.where(warm.estimate == 1, warm.v * warm[gate_q], bq)
            # Volumes and OHLC extrema become visible at completion only.
            bars["o"][i] = warm.o
            for key in ["h", "l", "c"]:
                bars[key][i + 4] = warm[key]
            bars["q"][i[0] : i[-1] + 5] = 0
            bars["q"][i + 4] = bq
            if venue == "gate":
                history = read_bars("gate", s, "spot")
                j = pos(history.ms.to_numpy())
                for k in ["q", "v", "c"]:
                    spot[k][j] = history[k]
            tapes = []
            if venue != "gate":
                for date in dates(venue):
                    j = pos(ms(date) - 28800000)
                    for isspot in [False, True]:
                        file, _ = chunks(kind_name(venue, s, isspot, date))
                        with np.load(file) as z:
                            inject(spot if isspot else bars, j, z["bars"])
                            if not isspot and (venue == "okx" or bitget_dump):
                                tapes.append(
                                    np.column_stack([z[k] for k in ["ts", "px", "qty"]])
                                )
            for key in staged(venue, s):
                _, _, isspot, date, a, b = key
                j = pos(ms(date) + 54000000) + a
                with np.load(names(key)[0]) as z:
                    if venue == "gate":
                        inject(spot if isspot else bars, j, z["bars"])
                    elif venue == "bitget":
                        for col in ["o", "c", "v"]:
                            if date == "2026-12-28" and a > 8:
                                continue
                            archive = bars[col][j : j + b - a]
                            api = z["bars"][:, COLUMNS.index(col)]
                            self.tape_quality.append(
                                dict(
                                    date=date,
                                    asset=s,
                                    minute=a,
                                    field=col,
                                    count=len(api),
                                    diff=int(
                                        (
                                            ~np.isclose(
                                                archive,
                                                api,
                                                rtol=1e-8,
                                                atol=1e-9,
                                                equal_nan=True,
                                            )
                                        ).sum()
                                    ),
                                )
                            )
                    if not isspot and not bitget_dump:
                        tapes.append(
                            np.column_stack([z[k] for k in ["ts", "px", "qty"]])
                        )
            tape = np.concatenate(tapes)
            tape = tape[np.argsort(tape[:, 0], kind="stable")]
            timestamps = tape[:, 0].astype("i8")
            for day in DAYS:
                t = pos(ms(day) + 54000000)
                for k in TIMES:
                    start = when(t + k)
                    left, right = np.searchsorted(timestamps, [start, start + 62000])
                    if left != right:
                        self.bytime[s][t + k] = (
                            timestamps[left:right],
                            tape[left:right, 1],
                            tape[left:right, 2],
                        )
            self.bars[s] = bars
            self.spot[s] = spot
            self.build_mark(venue, s)
            # Settlement is at the scheduled instant. Using the mark open is
            # explicitly marked as a proxy on all three exchanges.
            rates = read_csv(venue, s, "rates")
            self.fund[s] = {"ms": rates.ms.to_numpy(), "rate": rates.rate.to_numpy()}
            f = self.fund[s]
            ix = pos(f["ms"]) - MARK_OFFSET
            f["proxy"] = np.ones(len(rates), dtype=bool)
            for k, c in [
                ("price", "o"),
                ("mark_open", "o"),
                ("mark_high", "h"),
                ("mark_low", "l"),
            ]:
                f[k] = self.mark[s][c][ix]
            q = {}
            if venue != "bitget":
                v = read_csv(venue, s, "oi")
                q = dict(zip(pos(v.ms), v.oi, strict=True))
            self.oi[s] = q
        self.valid = opening(self)
        ok = self.valid[self.valid.signal]
        if venue == "gate":
            a = preliminary().query("signal").reset_index(drop=True)
            assert (
                ok.date.tolist() == a.date.tolist()
                and ok.asset.tolist() == a.asset.tolist()
            )
        if venue == "bitget":
            assert not self.valid[self.valid.date == "2026-12-28"].signal.any()
        for row in ok.itertuples():
            for k in (1, 6, 241, 242, 246, 247, 421, 426, 481, 486):
                if row.t + k not in self.bytime[row.asset]:
                    raise ValueError((venue, row.date, k))

    def request(self, s, i, side):
        if i not in self.bytime[s] and self.mode in ("gate", "bitget"):
            from venue_windows import pages
            from common import cache_bytes

            a = when(i) // 1000
            name = DIR / f"{self.mode}_{s}_{a}_more.json"
            if not name.exists():
                rows, records = pages(self.mode, s, False, a, a + 62)
                cache_bytes(name, json.dumps([rows, records]).encode())
            rows, records = json.loads(name.read_bytes())
            self.retries.extend(records)
            frame = pd.DataFrame(rows, columns=["id", "ts", "px", "qty"]).sort_values(
                ["ts", "id"]
            )
            assert frame.id.is_unique
            self.bytime[s][i] = tuple(
                frame[k].to_numpy(dtype=float) for k in ("ts", "px", "qty")
            )
        return super().request(s, i, side)

    def build_mark(self, v, s):
        x = read_bars(v, s, "mark")
        marks = {k: dense(MARK_OFFSET) for k in ["o", "h", "l", "c"]}
        j = pos(x.ms.to_numpy()) - MARK_OFFSET
        if v == "gate":
            # 5m mark close held until the next complete bar. Extremes produce
            # a deliberately conservative risk envelope, not trading inputs.
            for k in range(5):
                for f in ["o", "h", "l"]:
                    marks[f][j + k] = x[f]
                valid = j + 4 + k < len(marks["c"])
                marks["c"][j[valid] + 4 + k] = x.c.values[valid]
        else:
            for k in marks:
                marks[k][j] = x[k]
        self.mark[s] = marks

    def range(self, asset, start, end, kind="mark"):
        if self.mode == "gate" and kind == "print":
            # Gate was collected at 1m for decisions, 5m for the later path.
            h, low = super().range(asset, start, end, "print")
            ix = np.arange(start, end) // 5 * 5 + 4
            highs = self.bars[asset]["h"][ix]
            lows = self.bars[asset]["l"][ix]
            return np.fmax(highs, h), np.fmin(lows, low)
        return super().range(asset, start, end, kind)

    def minimum(self, p):
        return self.contracts[p.asset][1]

    def step(self, p):
        return self.contracts[p.asset][0]
