"""Execution calendar for verified advance closure notices.

A signal is canceled only once an announcement has aged 15 minutes. A
historical stop in prints is evidence to inspect, never an input to cancel
an order. A compulsory settlement is effective at the official time even if
a position was opened before the announcement. No authenticated API.
"""

import argparse
from functools import lru_cache
import gzip
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from archive import CACHE, SOURCE, TABLE
from external import article, manifest, raw
from news import DETAIL
from panel import CAL, calendar, panel

# Exact old listing identifiers, not current pair membership. LUNA's final
# notice specified auction/termination only, no earlier close-only instant.
TERMS = (
    ("LUNA@", "ef3ce76d5c2d45ee9b6dc3f281cde744", None, "2022-05-12 15:30"),
    (
        "COCOS@",
        "45852dc155b641bc9e1c23bc41d8ded6",
        "2023-05-25 08:30",
        "2023-05-25 09:00",
    ),
    (
        "MATIC@",
        "6a6de383727f4659a3050f7982e1620f",
        "2024-09-04 08:30",
        "2024-09-04 09:00",
    ),
    ("FTM", "aec6fcbc84b749eeab6690e6bcac2f3d", "2025-01-06 08:30", "2025-01-06 09:00"),
    ("BNX", "2f963977c7274e0583f16f2e26987b61", "2025-03-17 08:30", "2025-03-17 09:00"),
    ("TON", "fe307fba935b44698fde4db01e84a7eb", "2026-06-23 08:30", "2026-06-23 09:00"),
)


def discover():
    # The catalog is rolling. Replication normally reads the published six
    # rows instead of replacing that snapshot with a new catalog.
    pages, items = [], []
    for k in (49, 157, 161, 48):
        m, z, total = article((k, 1))
        pages.append(m)
        items.extend(dict(r, index_file=m[0]) for r in z)
        with ThreadPoolExecutor(2) as pool:
            jobs = ((k, i) for i in range(2, math.ceil(total / 50) + 1))
            for meta, records, _ in pool.map(article, jobs):
                pages.append(meta)
                items.extend(dict(r, index_file=meta[0]) for r in records)
    a = pd.DataFrame(items).drop_duplicates("code").set_index("code")
    fixed = a.loc[[r[1] for r in TERMS], ["title", "releaseDate", "index_file"]]
    fixed.to_csv(SOURCE / "closure_index.csv")
    wanted = set(fixed.index_file)
    manifest("closure_pages", [m for m in pages if m[0] in wanted])


def text_content(x):
    if x.get("node") == "text":
        return x.get("text", x.get("value", ""))
    return "".join(text_content(o) for o in x.get("child", [])) + (
        "\n" if x.get("tag") in ("p", "li", "h2", "h3", "h4") else ""
    )


def fetch():
    saved = pd.read_csv(SOURCE / "closure_index.csv").set_index("code")
    rows, entries = [], []
    for symbol, code, cut, close in TERMS:
        f = f"articles/{code}.json"
        m = raw((f, DETAIL + code))
        assert m[2] > 0
        rows.append(m)
        data = (CACHE / f).read_bytes()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        b = json.loads(data)["data"]
        doc = text_content(json.loads(b["body"]))
        rec = saved.loc[code]
        date = int(rec.releaseDate)
        assert b["code"] == code and b["title"] == rec.title
        pub = int(b["publishDate"])
        assert abs(date - pub) <= 60000 and str(b["version"]) == "1"
        assert int(b.get("lastUpdateTime") or 0) <= max(date, pub)
        assert close in doc and "automatic settlement" in doc.lower()
        assert symbol.rstrip("@") in doc
        if cut:
            assert cut in doc and re.search(
                "new (positions|orders)|suspend trading", doc, re.I
            )
        # Manual transcription of the USD-M clauses. Not a generic parser:
        # MATIC also has a different time for its coin-margined contract.
        known = pd.to_datetime(max(date, pub), unit="ms") + pd.Timedelta(minutes=15)
        assert known < pd.Timestamp(cut or close)
        entries.append(
            dict(
                symbol=symbol,
                code=code,
                published=pd.to_datetime(pub, unit="ms"),
                release=pd.to_datetime(date, unit="ms"),
                version=b["version"],
                last_update_ms=b.get("lastUpdateTime") or 0,
                eligible_from=known,
                restrict_from=cut,
                settlement=close,
                url="https://www.binance.com/en/support/announcement/detail/" + code,
            )
        )
    manifest("closure_details", rows)
    pd.DataFrame(entries).to_csv(SOURCE / "closures.csv", index=False)


@lru_cache(maxsize=1)
def terms():
    x = pd.read_csv(
        SOURCE / "closures.csv",
        parse_dates=["eligible_from", "restrict_from", "settlement"],
    )
    assert list(x.symbol) == [s for s, *_ in TERMS]
    assert x.symbol.is_unique and (x.eligible_from < x.settlement).all()
    return x


def minutes_since_start(t):
    return int((pd.Timestamp(t) - CAL[0]) // pd.Timedelta(minutes=1))


def exchange_times(z, notices=None):
    """No new positions from cutoff. Compulsory settlement at a 5m boundary."""
    out = np.full((len(z), 2), np.iinfo(np.int32).max, dtype="i4")
    for row in (terms() if notices is None else notices).itertuples():
        selected = z.symbol.eq(row.symbol)
        end = minutes_since_start(row.settlement)
        cut = (
            end
            if pd.isna(row.restrict_from)
            else minutes_since_start(row.restrict_from)
        )
        assert end % 5 == 0 and cut <= end
        out[selected, 0] = cut
        out[selected, 1] = end
    return out


@lru_cache(maxsize=1)
def restricted_slots():
    z, r = calendar()
    result = []
    for rec in terms().itertuples():
        i, j = np.where(z.symbol.eq(rec.symbol).values[r])
        # Every date comes from lagged membership. No lookup of future prints.
        slots = (i[:, None] * 96 + np.arange(96)).ravel()
        ranks = np.repeat(j, 96)
        when = CAL[0] + pd.to_timedelta(slots * 15, unit="min")
        known = when >= rec.eligible_from
        cutoff = rec.settlement if pd.isna(rec.restrict_from) else rec.restrict_from
        result.append((slots[known], ranks[known], minutes_since_start(cutoff)))
    return result


def eligible(sig, hold, restrictions=None):
    """Keep the original ranking. Do not select a replacement for a blocked signal."""
    limits = restricted_slots() if restrictions is None else restrictions
    out = sig
    for slots, ranks, cut in limits:
        # Require the latest planned exit (7m delay) strictly before cut.
        # All registered delays produce identical exclusions on these 15m grids.
        sel = (slots < len(sig)) & (slots * 15 + 7 + hold >= cut)
        if not sel.any():
            continue
        if out is sig:
            out = sig.copy()
        out[slots[sel], ranks[sel]] = 0
    return out


def scan():
    """Audit other exits too, including the first day after a simulated outage."""
    from archive import OUTAGES

    z, r = calendar()
    tape = panel("minute")
    prior = CAL.get_indexer(pd.DatetimeIndex(OUTAGES) - pd.Timedelta(days=1))
    use = np.unique(np.r_[r.ravel(), r[:-1].ravel() + 1, r[prior].ravel() + 2])
    out = []
    for section in np.array_split(use, 100):
        v = tape[section, :, 3] > 0
        last = np.where(v.any(1), 1439 - np.argmax(v[:, ::-1], 1), -1)
        out.append(z.iloc[section].assign(last=last, active=v.sum(1)))
    data = pd.concat(out, ignore_index=True)
    data["admitted"] = data["rank"].gt(0)
    missing = data[data["last"] < 1439].copy()
    joined = missing.merge(
        terms()[["symbol", "settlement", "restrict_from"]],
        on="symbol",
        how="left",
        validate="many_to_one",
    )
    joined["same_or_later_date"] = joined.date.ge(joined.settlement.dt.normalize())
    joined.to_csv(TABLE / "closure_coverage.csv", index=False)
    print(
        "screened",
        len(data),
        "truncated",
        len(joined),
        "unexplained",
        sum(~joined.same_or_later_date),
    )
    assert joined.same_or_later_date.all()
    return joined


def impact():
    """Summarize the retired estimates without replaying prohibited orders."""
    before = pd.read_csv(TABLE / "superseded.csv")
    after = pd.read_csv(TABLE / "scenarios.csv")
    after = after[after.scenario.eq("base")]
    table = before.merge(
        after[before.columns],
        on=["rule", "period"],
        suffixes=("_retired", "_corrected"),
        validate="one_to_one",
    )
    assert len(table) == len(before) == len(after)
    for field in ("entries", "forced", "final", "cagr", "drawdown"):
        table["change_" + field] = (
            table[field + "_corrected"] - table[field + "_retired"]
        )
    withdrawn = pd.read_csv(TABLE / "superseded_entries.csv")
    old = withdrawn.groupby(["rule", "period"])[
        ["at_cut", "planned_late", "past"]
    ].sum()
    table = table.merge(old, on=["rule", "period"], how="left", validate="one_to_one")
    for col in ("at_cut", "planned_late", "past"):
        table[col] = table[col].fillna(0).astype(int)
    table.to_csv(TABLE / "closure_impact.csv", index=False, float_format="%.11g")
    print(
        table.groupby("period")[
            ["at_cut", "planned_late", "past", "forced_corrected"]
        ].sum()
    )
    print(table.groupby("period").change_cagr.agg(["min", "max"]))


def residuals():
    """Trace every residual among scheduled scenarios and independent restarts."""
    from dataclasses import replace
    from accounting import reconstruct
    from evaluate import write_csv
    from replay import Account, SCENARIOS, signal
    from signals import HORIZONS

    primary = pd.read_csv(TABLE / "scenarios.csv")
    reset = pd.read_csv(TABLE / "restarts.csv").assign(
        scenario="base", period="restart"
    )
    refs = pd.concat([primary, reset], ignore_index=True)
    records = []
    a = Account()
    for rec in refs[refs.forced > 0].itertuples():
        start = CAL.get_loc(rec.start)
        end = CAL.get_loc(rec.end) + 1
        config = SCENARIOS[rec.scenario]
        s = signal(rec.rule)
        h = HORIZONS[rec.rule]

        def replay_one(case):
            daily, events = a.run(s, h, start, end, case, log=True)
            ep, audit = reconstruct(a, s, h, start, end, case, daily, events)
            assert max(audit["stress_diff"], audit["nav_diff"]) < 2e-7
            t = events[events.action == 4]
            return daily.nav.iloc[-1], t, ep[ep.terminal]

        final, t, epis = replay_one(config)
        assert (
            np.isclose(final, rec.final, rtol=0, atol=1e-6)
            and len(t) == len(epis) == rec.forced
        )
        severe, extreme, _ = replay_one(replace(config, severe=True))
        for x in t.itertuples():
            row = int(x.row)
            identity = a.z.symbol.iloc[row]
            stop = int(x.minute)
            matched = epis[epis.end.eq(stop) & epis.symbol.eq(identity)]
            assert len(matched) == 1
            q = matched.iloc[0]
            first = extreme[extreme.row.eq(row) & extreme.minute.eq(stop)]
            assert len(first) == 1
            records.append(
                dict(
                    rule=rec.rule,
                    period=rec.period,
                    scenario=rec.scenario,
                    origin=rec.start,
                    symbol=identity,
                    opened=CAL[0] + pd.Timedelta(minutes=int(q.start)),
                    valued=CAL[0] + pd.Timedelta(minutes=stop),
                    scheduled=stop == a.hours[row, 1],
                    side="long" if x.signed_qty < 0 else "short",
                    remaining=abs(x.signed_qty),
                    proxy=x.execution,
                    penalty=x.cost,
                    stress_penalty=first.cost.iloc[0],
                    final=final,
                    stress_final=severe,
                    cagr=rec.cagr,
                    stress_cagr=(severe / 1000) ** (365 / (end - start)) - 1,
                )
            )
    assert len(records) == refs.forced.sum()
    out = pd.DataFrame(records)
    write_csv(out, "residuals")
    print(out.groupby(["symbol", "period", "scheduled", "valued", "side"]).size())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "modes", nargs="+", choices=["discover", "fetch", "scan", "impact", "residuals"]
    )
    for k in p.parse_args().modes:
        {
            "discover": discover,
            "fetch": fetch,
            "scan": scan,
            "impact": impact,
            "residuals": residuals,
        }[k]()
