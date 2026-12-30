"""Ex-post event exposure, not a calendar available to the model."""

import json
import re
from datetime import datetime
import pandas as pd
from bs4 import BeautifulSoup
from common import SRC, CACHE, cache_bytes, csv, digest, get
from sim import Market, run, stats
from baselines import orders
from opportunities import within
from performance import CORE, decisions

HOST = "https://www.federalreserve.gov"
AGENDA = HOST + "/monetarypolicy/fomccalendars.htm"
SPEECHES = HOST + "/json/ne-speeches.json"


def download():
    receipts = []

    def pull(link, name):
        p = CACHE / name
        if not p.exists():
            cache_bytes(p, get(link))
        receipts.append(dict(url=link, sha256=digest(p), bytes=p.stat().st_size))
        return p.read_bytes()

    page = BeautifulSoup(pull(AGENDA, "fomc.html"), "html.parser")
    # The first minutes release in 2021 belongs to the Dec 2020 meeting,
    # absent from the current rolling calendar page.
    link = HOST + "/newsevents/pressreleases/monetary20210106a.htm"
    prior = BeautifulSoup(pull(link, "jan2021.html"), "html.parser")
    assert (
        "Minutes of the Federal Open Market Committee, December 15-16, 2020"
        in prior.title.get_text(" ", strip=True)
    )
    events = [dict(date="2021-01-06", kind="minutes", time="", chair=False, url=link)]
    for a in page.find_all("a", href=True):
        url = a.get("href")
        statement = re.search(r"pressreleases/monetary(20\d{6})a\.htm$", url)
        if statement and "Press Conference" in a.parent.parent.get_text(
            " ", strip=True
        ):
            day = datetime.strptime(statement.group(1), "%Y%m%d")
            events.append(
                dict(
                    date=day.date().isoformat(),
                    kind="statement",
                    time="",
                    chair=False,
                    url=HOST + url,
                )
            )
        elif re.search(r"fomcminutes20\d{6}\.htm$", url):
            body = a.parent.get_text(" ", strip=True)
            match = re.search(r"Released ([A-Za-z]+ \d{1,2}, \d{4})", body)
            if not match:
                continue
            day = datetime.strptime(match.group(1), "%B %d, %Y")
            events.append(
                dict(
                    date=day.date().isoformat(),
                    kind="minutes",
                    time="",
                    chair=False,
                    url=HOST + url,
                )
            )
    for ob in json.loads(pull(SPEECHES, "ne-speeches.json").decode("utf-8-sig")):
        if "d" not in ob:
            continue
        if datetime.strptime(ob["d"].split()[0], "%m/%d/%Y").year < 2021:
            continue
        d = datetime.strptime(ob["d"], "%m/%d/%Y %I:%M:%S %p")
        hm = d.hour * 60 + d.minute
        if not 570 <= hm <= 1081:
            continue
        url = ob["l"]
        events.append(
            dict(
                date=d.date().isoformat(),
                kind="speech",
                time=d.strftime("%H:%M"),
                chair=ob["s"].startswith("Chair "),
                url=HOST + url if url.startswith("/") else url,
            )
        )
    x = pd.DataFrame(events).drop_duplicates()
    x = x[within(x, "all")].sort_values(["date", "kind", "time", "url"])
    assert len(x[x.kind == "statement"]) == 47
    assert len(x[x.kind == "minutes"]) == 48
    assert len(x[(x.date == "2025-08-22") & x.chair & (x.time == "10:00")]) == 1
    csv(receipts, "fed_sources.csv", SRC)
    csv(x, "fed_calendar.csv.gz", SRC)
    return x


def main():
    x = download()
    print(x.groupby("kind").size(), flush=True)
    s = x.kind == "speech"
    eventsets = dict(
        meeting=x.kind == "statement",
        minutes=x.kind == "minutes",
        chair=s & x.chair,
        board=s,
        standard=(~s) | x.chair,
        broad=x.date.notna(),
    )
    m = Market("gaps", want_spot=False)
    d = decisions()
    rows = []
    traces = []
    for name, mask in eventsets.items():
        dates = set(x.loc[mask, "date"])
        for period in ("test", "late"):
            sample = d[within(d, period)]
            for rule in CORE:
                q = orders(sample, rule)
                q2 = [z for z in q if z.date not in dates]
                before, _ = run(m, q)
                after, _ = run(m, q2, risk=True)
                on = before[before.date.isin(dates)]
                info = stats(after, period)
                rows.append(
                    dict(
                        period=period,
                        rule=rule,
                        event=name,
                        count=len(on),
                        event_pnl=on.net.sum(),
                        original=before.net.sum(),
                        **info,
                    )
                )
                if period == "test":
                    traces.append(
                        on[["date", "asset", "side", "gross", "net", "net_bp"]].assign(
                            event=name, rule=rule
                        )
                    )
    csv(rows, "fed_exclusions.csv")
    csv(pd.concat(traces), "fed_exposure.csv.gz")
    print(
        pd.DataFrame(rows)
        .query("period=='test' and rule=='M2_8'")[
            ["event", "count", "event_pnl", "net", "mtm_dd"]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
