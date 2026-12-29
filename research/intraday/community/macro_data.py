"""Official release statements. No values from later revisions or market consensus."""

from datetime import date, datetime, timezone
from fractions import Fraction
from hashlib import sha256
from html import unescape
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo
import csv
import re
import time

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "cache" / "events"
SOURCES = ROOT / "sources"
PAGES = {
    "FOMC": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    "CPI": "https://www.bls.gov/bls/news-release/cpi.htm",
}
BASELINE = (
    "https://www.federalreserve.gov/newsevents/pressreleases/monetary20201216a.htm"
)
NY = ZoneInfo("America/New_York")
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"


def get(tag, url):
    path = DEST / (tag + ".html")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        req = Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; research browser; public-source review)"
            },
        )
        with urlopen(req, timeout=85) as f:
            raw = f.read()
        if len(raw) < 8000 or b"</html>" not in raw.lower():
            raise IOError(f"incomplete {tag}")
        path.write_bytes(raw)
        time.sleep(0.35)
    raw = path.read_bytes()
    try:
        x = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        x = raw.decode("cp1252")
    return x, dict(url=url, bytes=len(raw), sha256=sha256(raw).hexdigest())


def body(x):
    x = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", x, flags=re.I | re.S)
    s = unescape(re.sub(r"<[^>]*>", " ", x))
    return " ".join(s.split()).translate(str.maketrans("‑‐–−", "----"))


def links(key, page):
    out = {}
    for url, txt in re.findall(
        r'<a\b[^>]*?\bhref\s*=\s*["\']([^"\']+)["\'][^>]*>(.*?)</a>', page, re.I | re.S
    ):
        if key == "FOMC":
            hit = re.search(r"/pressreleases/monetary(202[1-6]\d{4})a\.htm$", url)
            if not hit or body(txt) != "HTML":
                continue
            d = datetime.strptime(hit[1], "%Y%m%d").date()
        else:
            hit = re.search(r"/archives/cpi_(\d{4}202[1-6])\.htm$", url)
            if not hit:
                continue
            d = datetime.strptime(hit[1], "%m%d%Y").date()
        if not date(2021, 1, 1) <= d < date(2026, 12, 1):
            continue
        target = urljoin(PAGES[key], url)
        assert target.startswith(
            PAGES[key].split("/", 3)[0] + "//" + PAGES[key].split("/", 3)[2] + "/"
        )
        assert out.setdefault(d, target) == target
    return dict(sorted(out.items()))


def bp(rate):
    x = sum(Fraction(k) for k in rate.replace("-", " ").split()) * 100
    assert x.denominator == 1
    return x.numerator


def fed(row, d):
    assert "issues FOMC statement" in row
    clock = re.search(r"For release at (\d{1,2}:\d\d) p\.m\. (E[SD]T)", row)
    assert clock and clock[1] == "2:00"
    moment = datetime(d.year, d.month, d.day, 14, tzinfo=NY)
    assert clock[2] == moment.tzname()
    when = re.search(
        rf"({MONTH} \d{{1,2}}, 20\d\d) Federal Reserve issues FOMC statement For release",
        row,
    )
    assert when and datetime.strptime(when[1], "%B %d, %Y").date() == d
    rate = re.search(
        r"target range for the federal funds rate (?:by (?:1/4|1/2) percentage point )?(?:at|to|of) ([0-9 /.-]+) to ([0-9 /.-]+) percent",
        row.replace("¼", "1/4").replace("½", "1/2").replace("¾", "3/4"),
    )
    assert rate, row[row.index("target range") :][:112]
    lo, hi = bp(rate[1]), bp(rate[2])
    assert hi - lo == 25 and 0 <= lo <= 1000
    return moment, lo, hi


def cpi(row, d):
    x = re.search(
        rf"embargoed until (\d{{1,2}}:\d\d) a\.m\. \(ET\) (?:[A-Za-z]+,? )?({MONTH} \d{{1,2}}, 20\d\d)",
        row,
        re.I,
    )
    assert x and x[1] == "8:30" and datetime.strptime(x[2], "%B %d, %Y").date() == d
    assert "CONSUMER PRICE INDEX" in row.upper()
    return datetime(d.year, d.month, d.day, 8, 30, tzinfo=NY), None, None


def main():
    registry = []
    for group in PAGES:
        root, identity = get(group + "_index", PAGES[group])
        refs = links(group, root)
        print(group, len(refs), min(refs), max(refs), flush=True)
        assert len(refs) == (47 if group == "FOMC" else 70)
        if group == "FOMC":
            refs = {date(2020, 12, 16): BASELINE, **refs}
        prior = None
        for d, url in refs.items():
            raw, record = get(group + "_" + str(d), url)
            text = body(raw)
            try:
                local, lo, hi = (fed if group == "FOMC" else cpi)(text, d)
            except (ValueError, AssertionError) as error:
                begin = text.lower().find(
                    "for release" if group == "FOMC" else "embargoed"
                )
                print(
                    "review",
                    group,
                    d,
                    repr(error),
                    text[max(begin - 98, 0) : begin + 134],
                    flush=True,
                )
                continue
            unchanged = (
                (lo, hi) == prior if prior is not None and group == "FOMC" else None
            )
            if group == "FOMC":
                prior = lo, hi
            registry.append(
                dict(
                    kind=group,
                    day=d.isoformat(),
                    local=local.isoformat(),
                    utc=local.astimezone(timezone.utc).isoformat(),
                    lower_bp=lo,
                    upper_bp=hi,
                    unchanged=unchanged,
                    **record,
                    index_url=identity["url"],
                    index_sha256=identity["sha256"],
                )
            )
            if len(registry) % 10 == 0:
                print(len(registry), group, d, flush=True)
    assert len(registry) == 118 and len({r["utc"] for r in registry}) == len(registry)
    with (SOURCES / "macro_calendar.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=registry[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(registry)


if __name__ == "__main__":
    main()
