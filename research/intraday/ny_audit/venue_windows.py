"""Public millisecond prints on Gate and Bitget.

Gate page numbers for spot, offsets for derivatives. Bitget's archive dumps
have only second precision here, so also download the public millisecond API.
"""

import argparse
import json
import io
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlencode
import orjson
import numpy as np
import pandas as pd
from common import SRC, get, csv, cache_bytes, ms, MAJORS, digest
from venue_sources import GATE, BG, DAYS, DIR
from venue_trades import candles, TIMES

CACHE = DIR / "samples"
CACHE.mkdir(exist_ok=True, parents=True)
GSPOT = "https://api.gateio.ws/api/v4/spot/trades"
MAX = 1000
LABELS = "id stamp px qty".split()


def preliminary():
    x = pd.DataFrame(dict(date=DAYS))
    t = np.array([ms(d) + 54000000 for d in DAYS])
    for s in MAJORS:
        a = pd.read_csv(
            SRC / f"gate_{s}_5m.csv.gz", float_precision="round_trip"
        ).set_index("ms")
        x[s] = a.c[t - 300000].to_numpy() / a.c[t - 2100000].to_numpy() - 1
    x["asset"] = np.where(x.BTC.abs() >= x.ETH.abs(), "BTC", "ETH")
    x["signal"] = x[["BTC", "ETH"]].abs().max(1) >= 0.006
    return x


def pages(venue, s, spot, start, stop):
    rows = []
    info = []
    cursor = 0
    q = s + "_USDT"
    if venue == "gate":
        unit = float(
            json.loads((SRC / f"gate_{s}_contract.json").read_bytes())[
                "quanto_multiplier"
            ]
        )
    # Shorten a busy window before the exchange's pagination offset cap.
    for page in range(1, 151):
        if page > 95 and stop - start > 1:
            mid = (start + stop) // 2
            one, left = pages(venue, s, spot, start, mid)
            two, right = pages(venue, s, spot, mid, stop)
            return one + two, left + right
        headers = None
        if venue == "gate":
            params = {"from": start, "to": stop, "limit": MAX}
            if spot:
                url = GSPOT
                params.update(currency_pair=q, page=page)
            else:
                url = GATE + "trades"
                headers = {"X-Gate-Size-Decimal": "1"}
                params.update(contract=q, offset=(page - 1) * MAX)
        else:
            assert not spot
            url = BG + "fills-history"
            params = dict(
                symbol=s + "USDT",
                productType="USDT-FUTURES",
                startTime=start * 1000,
                endTime=stop * 1000 - 1,
                limit=MAX,
            )
            if cursor:
                params["idLessThan"] = cursor
        uri = url + "?" + urlencode(params)
        data = get(uri, attempts=7, headers=headers)
        time.sleep(0.28 if venue == "gate" else 0.18)
        z = orjson.loads(data)
        if venue == "bitget":
            if z["code"] != "00000":
                raise ValueError((uri, z["code"]))
            values = z["data"]
            r = [
                (
                    int(w["tradeId"]),
                    int(w["ts"]),
                    float(w["price"]),
                    float(w["size"]) * (1 if w["side"].lower() == "buy" else -1),
                )
                for w in values
            ]
        elif spot:
            r = [
                (
                    int(v["id"]),
                    float(v["create_time_ms"]),
                    float(v["price"]),
                    float(v["amount"]) * (1 if v["side"] == "buy" else -1),
                )
                for v in z
            ]
        else:
            r = [
                (
                    int(v["id"]),
                    round(float(v["create_time"]) * 1000),
                    float(v["price"]),
                    float(v["size"]) * unit,
                )
                for v in z
            ]
        if r:
            if cursor and r[-1][0] >= cursor:
                raise ValueError(("page did not advance", uri))
            cursor = r[-1][0]
        rows.extend(r)
        info.append(
            dict(
                url=uri,
                rows=len(r),
                sha256=hashlib.sha256(data).hexdigest(),
                bytes=len(data),
                first_id=r[0][0] if r else None,
                last_id=r[-1][0] if r else None,
            )
        )
        if len(r) < MAX:
            break
    else:
        raise ValueError(("pagination", start, stop))
    return rows, info


def names(key):
    venue, s, spot, day, a, b = key
    stem = f"{venue}_{s}_{'spot' if spot else 'perp'}_{day}_{a}_{b}"
    return CACHE / (stem + ".npz"), CACHE / (stem + ".json")


def download(key):
    dst, rec = names(key)
    if rec.exists() and dst.exists():
        record = json.loads(rec.read_bytes())
        if digest(dst) == record["parsed"]:
            return record
    venue, s, spot, day, a, b = key
    t = ms(day) // 1000 + 54000
    start, stop = t + a * 60, t + b * 60
    raw, info = pages(venue, s, spot, start, stop)
    frame = pd.DataFrame(raw, columns=LABELS)
    if len(frame):
        frame = frame.sort_values(["stamp", "id"], ignore_index=True)
        assert not frame.id.duplicated().any()
        assert (frame.px > 0).all() and (frame.qty != 0).all()
        assert frame.stamp.min() >= start * 1000 and frame.stamp.max() < stop * 1000
        stamps = frame.stamp.to_numpy(dtype="f8")
        px = frame.px.to_numpy()
        qty = frame.qty.to_numpy()
        bars = candles(stamps.astype("i8"), px, qty, start * 1000)[: b - a]
    else:
        stamps = px = qty = np.array([], dtype="f8")
        bars = np.zeros((b - a, 9))
        bars[:, :4] = np.nan
    needed = np.zeros(len(stamps), dtype=bool)
    if not spot:
        for period in TIMES:
            offset = (t + period * 60) * 1000
            needed |= (stamps >= offset) & (stamps < offset + 62000)
    buf = io.BytesIO()
    np.savez_compressed(
        buf, bars=bars, ts=stamps[needed].astype("i8"), px=px[needed], qty=qty[needed]
    )
    cache_bytes(dst, buf.getvalue())
    record = dict(
        venue=venue,
        asset=s,
        spot=spot,
        date=day,
        a=a,
        b=b,
        rows=len(raw),
        kept=int(needed.sum()),
        pre_ms=int(stamps.min() - start * 1000) if len(stamps) else None,
        last_ms=int(stop * 1000 - stamps.max()) if len(stamps) else None,
        gaps=int((frame.id.diff() > 1).sum()),
        reverse=int((frame.id.diff() < 0).sum()),
        noninteger=int((stamps % 1000 != 0).sum()),
        empty=int((bars[:, 6] == 0).sum()),
        parsed=digest(dst),
        pages=info,
    )
    cache_bytes(rec, (json.dumps(record, sort_keys=True) + "\n").encode())
    return record


def keys(venue, days=None):
    if venue == "bitget":
        for d in days or DAYS:
            for s in MAJORS:
                for a, b in [(0, 8), (241, 249), (421, 428), (481, 488)]:
                    yield venue, s, False, d, a, b
        return
    frame = preliminary()
    if days:
        frame = frame[frame.date.isin(days)]
    for v in frame[frame.signal].itertuples():
        for a, b in [(0, 8), (241, 249), (421, 428), (481, 488)]:
            yield venue, v.asset, False, v.date, a, b
    for v in frame.itertuples():
        for s in MAJORS:
            for k in range(-35, 0, 5):
                yield venue, s, False, v.date, k, k + 5
    for v in frame[frame.signal].itertuples():
        for i in range(-30, 241, 15):
            yield venue, v.asset, True, v.date, i, min(i + 15, 241)
        for k in range(8, 241, 5):
            yield venue, v.asset, False, v.date, k, min(k + 5, 241)


def collect(venue, workers, days=None):
    todo = list(keys(venue, days))
    ok = []
    failed = []
    begin = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        fs = {pool.submit(download, key): key for key in todo}
        for f in as_completed(fs):
            try:
                rec = f.result()
                ok.append(rec)
                if len(ok) % 15 == 0 or len(ok) <= 4:
                    print(
                        venue,
                        len(ok),
                        len(todo),
                        len(rec["pages"]),
                        rec["rows"],
                        rec["empty"],
                        round(time.monotonic() - begin, 1),
                        flush=True,
                    )
            except Exception as e:
                print("failed", fs[f], repr(e)[:185], flush=True)
                failed.append(fs[f])
    if failed:
        raise RuntimeError(failed[:10])
    if days:
        return
    sorted_rows = sorted(ok, key=lambda v: (v["date"], v["asset"], v["spot"], v["a"]))
    actions = []
    for r in sorted_rows:
        for p in r.pop("pages"):
            actions.append(
                {**{k: r[k] for k in ["asset", "spot", "date", "a", "b"]}, **p}
            )
    csv(actions, venue + "_windows.csv.gz", SRC)
    csv(sorted_rows, venue + "_coverage.csv.gz", SRC)
    print(venue, len(actions), sum(z["rows"] for z in ok), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("venue", choices=["gate", "bitget"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--days", nargs="*")
    a = p.parse_args()
    collect(a.venue, a.workers, a.days)
