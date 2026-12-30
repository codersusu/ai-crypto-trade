"""Independent observation of large positive and negative P&L days.
Diagnostic examples only. They are never used as a signal or source of exclusions.
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from base import CAL, HOURS, SRC, TEMP, save
from holes import file
from mark_minutes import parse

SELECTED = [
    ("2026-12-03", "EVAA"),
    ("2026-12-02", "EVAA"),
    ("2022-05-10", "LUNA@"),
    ("2022-05-12", "LUNA@"),
    ("2026-05-06", "LAB"),
    ("2026-07-07", "LAB"),
    ("2021-10-07", "1000SHIB"),
    ("2025-04-09", "FARTCOIN"),
    ("2026-11-13", "AKE"),
    ("2026-12-04", "IDOL"),
]


def collect():
    sources = []
    daily = []
    marks = []
    for date, symbol in SELECTED:
        day = int((pd.Timestamp(date) - CAL[0]).days)
        ts = pd.Timestamp(date + " 10:00", tz="America/New_York").tz_convert("UTC")
        t = ts.hour * 60
        target = SimpleNamespace(date=date, symbol=symbol, t=t, day=day, oid=day)
        distinct = [t] if date != "2022-05-12" else [600, t]
        minutes = []
        for start in distinct:
            minutes.extend(range(start - 35, start + 7))
            for h in HOURS:
                k = start + h * 60
                if date != "2022-05-12" or k < 930:
                    minutes.extend(range(k, k + 60))
        minutes = np.unique(minutes)
        records = {}
        for kind in ["trades", "aggTrades"]:
            short = TEMP / (symbol + date + kind + ".json")
            if short.exists():
                rec, meta = json.loads(short.read_text())
            else:
                rec, meta = file(target, kind, minutes)
                short.write_text(json.dumps((rec, meta)))
            records[kind] = {int(k): v for k, v in rec.items()}
            sources.append(dict(symbol=symbol, date=date, **meta))
        for m in minutes:
            item = dict(symbol=symbol, date=date, minute=m)
            for k, fields in records.items():
                item.update({k + "_" + col: v for col, v in fields.get(m, {}).items()})
            daily.append(item)
        risk, meta = parse(symbol, date)
        sources.append(
            dict(oid=day, kind="mark1", rows=len(risk), matching=len(risk), **meta)
        )
        marks.append(
            pd.DataFrame(risk, columns=["low", "high", "close"]).assign(
                symbol=symbol, date=date, minute=np.arange(1440)
            )
        )
        print("checked tail", date, symbol, flush=True)
    save(pd.DataFrame(sources), SRC / "tail_sources.csv")
    save(pd.DataFrame(daily), SRC / "tail_windows.csv.gz")
    save(pd.concat(marks, ignore_index=True), SRC / "tail_marks.csv.gz")


if __name__ == "__main__":
    collect()
