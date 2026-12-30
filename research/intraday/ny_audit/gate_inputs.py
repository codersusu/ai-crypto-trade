"""The non-traded asset and delayed-judgement spot tape for the F controls."""

from common import SRC, csv
from venue_windows import download
from venue_market import secondary


def main():
    pages = []
    records = []
    for k in secondary():
        item = download(k)
        for p in item.pop("pages"):
            pages.append(
                {
                    **{
                        field: item[field]
                        for field in ("asset", "spot", "date", "a", "b")
                    },
                    **p,
                }
            )
        records.append(item)
        if len(records) % 7 == 0:
            print(k[3], len(records), len(pages), flush=True)
    csv(pages, "gate_extra_windows.csv.gz", SRC)
    csv(records, "gate_extra_coverage.csv.gz", SRC)


if __name__ == "__main__":
    main()
