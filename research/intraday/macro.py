"""Post-registration risk attribution using official BLS release clocks only.

No announcement value, revision, expectation or trade is fed into a strategy.
"""

import argparse
from datetime import datetime
import html
import re
import time

import numpy as np
import pandas as pd
from archive import CACHE, SOURCE, TABLE, START, END
from external import raw, manifest
from panel import CAL, calendar, panel, VOLUME, CLOSE, OPEN, VWAP

BASE = "https://www.bls.gov"
NY = "America/New_York"
ARCHIVES = {"cpi": "CPI", "empsit": "EMPLOYMENT"}


def parse_clock(text, day):
    plain = " ".join(html.unescape(re.sub(r"<[^>]*>", " ", text)).split())
    match = re.search(r"embargoed until(.{1,220})", plain, re.I)
    if not match:
        return None, "no_embargo"
    line = match[1]
    wall = re.search(r"(\d{1,2}):(\d\d)\s*([ap])\.?m\.?\s*\(ET\)", line, re.I)
    date = re.search(r"([a-z]+ \d{1,2},? 20\d\d)", line, re.I)
    if not wall or not date:
        return None, "unconfirmed"
    got = datetime.strptime(date[1].replace(",", ""), "%B %d %Y").date()
    if got != day.date():
        return None, "date_conflict"
    hour = int(wall[1]) % 12 + 12 * (wall[3].lower() == "p")
    ts = day.tz_localize(NY) + pd.Timedelta(hours=hour, minutes=int(wall[2]))
    return ts.tz_convert("UTC").tz_localize(None), "confirmed"


def fetch():
    records = []
    sources = []
    for prefix, label in ARCHIVES.items():
        p = f"bls/{prefix}.htm"
        m = raw((p, BASE + f"/bls/news-release/{prefix}.htm"))
        sources.append(m)
        assert m[2] > 0
        data = (CACHE / p).read_text(errors="replace")
        files = sorted(
            set(re.findall(rf"(/news.release/archives/{prefix}_(\d{{8}})\.htm)", data))
        )
        assert files
        for path, date in files:
            day = pd.to_datetime(date, format="%m%d%Y")
            if not (pd.Timestamp(START) <= day < pd.Timestamp(END)):
                continue
            name = "bls/" + path.split("/")[-1]
            existed = (CACHE / name).exists()
            f = raw((name, BASE + path))
            sources.append(f)
            if not existed:
                time.sleep(0.42)
            if f[2]:
                text = (CACHE / name).read_text(errors="replace")
                utc, status = parse_clock(text, day)
            else:
                status = "unavailable"
                utc = None
            records.append(
                dict(kind=label, day=day, utc=utc, status=status, url=BASE + path)
            )
        print(label, len(records), flush=True)
    manifest("bls", sources)
    df = pd.DataFrame(records).sort_values(["day", "kind"])
    assert not df.duplicated(["kind", "day"]).any()
    df.to_csv(SOURCE / "macro.csv", index=False)
    print(df.groupby(["kind", "status"]).size())


def markets(tape, z, r, ts):
    d = CAL.get_loc(ts.normalize())
    idx = r[d]
    u = ts.hour * 60 + ts.minute
    assert u >= 16 and u + 240 <= 1440
    data = tape[idx, u - 16 : u + 240]
    out = {}
    for i, asset in enumerate(z.symbol.values[idx]):
        q = data[i]
        # All windows are measured from the immediately preceding close.
        # Missing or idle endpoints remain unvalued.
        rec = {}
        for s, e in [
            (-15, 0),
            (0, 5),
            (0, 15),
            (0, 60),
            (0, 240),
            (5, 60),
            (15, 60),
            (60, 240),
        ]:
            p0, p1 = q[15 + s], q[15 + e]
            if p0[VOLUME] > 0 and p1[VOLUME] > 0:
                value = 1e4 * (p1[CLOSE] / p0[CLOSE] - 1)
            else:
                value = np.nan
            key = f"{'pre' if s < 0 else s}_{e}"
            rec[f"abs_{key}"] = abs(value)
            if s == 0:
                rec[f"return_{e}"] = value
        op, v = q[18, [OPEN, VWAP]]
        rec["dispersion_t2"] = abs(v / op - 1) * 1e4
        prior = q[17:19]
        rec["capacity50"] = float((prior[:, VWAP] * prior[:, VOLUME] >= 50000).all())
        rec["q15"] = (q[16:31, VWAP] * q[16:31, VOLUME]).sum()
        out[asset] = rec
    return pd.DataFrame.from_dict(out, orient="index")


def evaluate():
    z, r = calendar()
    tape = panel("minute")
    schedule = pd.read_csv(SOURCE / "macro.csv", parse_dates=["utc"])
    data = []
    for rec in schedule[schedule.status == "confirmed"].itertuples():
        when = rec.utc
        local = when.tz_localize("UTC").tz_convert(NY).tz_localize(None)
        prev = (
            (local - pd.Timedelta(days=7))
            .tz_localize(NY)
            .tz_convert("UTC")
            .tz_localize(None)
        )
        if prev.normalize() not in CAL:
            continue
        a = markets(tape, z, r, when)
        b = markets(tape, z, r, prev)
        same = a.index.intersection(b.index)
        groups = [
            ("BTC", ["BTC"]),
            ("ETH", ["ETH"]),
            ("alts", same.difference(["BTC", "ETH"])),
        ]
        for label, sym in groups:
            assert len(sym) > 0
            valid = a.loc[sym].notna() & b.loc[sym].notna()
            x = a.loc[sym].where(valid).median()
            y = b.loc[sym].where(valid).median()
            data.append(
                dict(
                    kind=rec.kind,
                    release=when,
                    comparison=prev,
                    group=label,
                    assets=len(sym),
                    overlap_release=bool((schedule.utc == prev).any()),
                    **{"event_" + k: v for k, v in x.items()},
                    **{"control_" + k: v for k, v in y.items()},
                )
            )
    df = pd.DataFrame(data)
    df.to_csv(
        TABLE / "macro_pairs.csv.gz",
        index=False,
        float_format="%.9g",
        compression=dict(method="gzip", mtime=0),
    )
    total = []
    for (kind, group), f in df.groupby(["kind", "group"]):
        for key in [n[6:] for n in df if n.startswith("event_")]:
            x = f["event_" + key]
            y = f["control_" + key]
            diff = (x - y).dropna().values
            draws = (
                np.random.default_rng(2601)
                .choice(diff, size=(5000, len(diff)))
                .mean(axis=1)
            )
            lo, hi = np.quantile(draws, [0.025, 0.975])
            total.append(
                dict(
                    kind=kind,
                    group=group,
                    metric=key,
                    n=len(diff),
                    contaminated_comparisons=int(f.overlap_release.sum()),
                    event_median=x.median(),
                    control_median=y.median(),
                    event_mean=x.mean(),
                    control_mean=y.mean(),
                    mean_difference=diff.mean(),
                    low=lo,
                    high=hi,
                    event_positive=(x.dropna() > 0).mean(),
                    above_baseline=(diff > 0).mean(),
                )
            )
    b = pd.DataFrame(total)
    b.to_csv(TABLE / "macro.csv", index=False, float_format="%.10g")
    print(
        b.query("metric in ['abs_0_5','dispersion_t2'] and group!='ETH'")
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.fetch:
        fetch()
    else:
        evaluate()
