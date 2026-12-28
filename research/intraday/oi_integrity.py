"""Verify the checksum of each available daily OI archive independently of parsing.

This separate manifest may run behind the original download. Any incomplete
files are left explicit. Re-run after the main archive finishes if necessary.
"""

import csv
from concurrent.futures import ThreadPoolExecutor
from archive import CACHE, keys, location, retrieve


def verify(key):
    d, s = key
    path, _ = location("oi", d, s)
    if not path.exists():
        return ("oi", d, s, "absent", 0, "", "")
    return retrieve(("oi", key, True))


def main():
    stats = {}
    with (CACHE / "oi_checks.csv").open("w") as f, ThreadPoolExecutor(5) as pool:
        out = csv.writer(f)
        out.writerow(
            ["kind", "period", "symbol", "status", "bytes", "sha256", "verified"]
        )
        for i, row in enumerate(pool.map(verify, keys("oi"))):
            out.writerow(row)
            stats[row[3]] = stats.get(row[3], 0) + 1
            if (i + 1) % 1000 == 0:
                print(i + 1, stats, flush=True)
                f.flush()
    print("Done", stats, flush=True)


if __name__ == "__main__":
    main()
