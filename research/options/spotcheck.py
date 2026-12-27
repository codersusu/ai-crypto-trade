"""Cross-check daily DVOL bar boundaries against selected hourly windows."""

from collect import assets, dt, ts, urlencode, batch, live, table, ROOT, cache
import csv

DATES = ["2025-01-02", "2025-06-05", "2025-12-25", "2026-01-15", "2026-06-04", "2026-12-17"]


def main():
    cache.mkdir(exist_ok=True)
    jobs = []
    for a in assets:
        for d in DATES:
            t = ts(dt.date.fromisoformat(d))
            jobs.append(
                (
                    a + "_hour_" + d,
                    live
                    + "get_volatility_index_data?"
                    + urlencode(
                        dict(
                            currency=a,
                            start_timestamp=t,
                            end_timestamp=t + 86400000 - 1,
                            resolution="3600",
                        )
                    ),
                )
            )
    files = batch(jobs)
    with open(ROOT / "indices.csv") as r:
        expected = {(q["asset"], q["day"]): float(q["dvol_close"]) for q in csv.DictReader(r)}
    rows = []
    for key, f in sorted(files.items()):
        cur, _, day = key.split("_")
        z = f["response"]["result"]["data"]
        t = ts(dt.date.fromisoformat(day))
        print(key, len(z), z[0][0], z[-1][0], t, z[-1][-1], expected[cur, day], flush=True)
        assert [x[0] for x in z] == list(range(t, t + 86400000, 3600000))
        assert abs(z[-1][-1] - expected[cur, day]) < 0.001
        rows.append(
            [
                cur,
                day,
                z[-1][0],
                z[-1][-1],
                expected[cur, day],
                f["url"],
                f["sha256"],
                f["captured"],
            ]
        )
    table(
        "hourly_check",
        ["asset", "day", "hour_ts", "hour_close", "day_close", "url", "sha256", "captured"],
        rows,
    )


if __name__ == "__main__":
    main()
