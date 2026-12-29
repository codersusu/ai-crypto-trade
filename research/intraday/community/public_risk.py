"""Verify liquidation-marker interpretation against the publisher's second table.

These are two exports of the same exchange records and hence not independent sources.
All row-level, wallet-linkable data stay in the local, ignored cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import urllib.request
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from public_fills import OUT, VERSIONS, MONTHS, COINS, retrieve, tokenise
from fill_collect import read_month
from public_data import SRC, T, ROOT, sha
from market import csv


def links():
    repo, version, _ = VERSIONS["fills"]
    folder = f"https://huggingface.co/api/datasets/{repo}/tree/{version}/liquidations"
    with urllib.request.urlopen(folder + "?limit=1000", timeout=60) as f:
        rows = json.load(f)
    data = {r["path"]: r for r in rows}
    for d in MONTHS:
        path = f"liquidations/liquidations_{d:%Y-%m}.parquet"
        meta = data[path]
        yield (
            d,
            SimpleNamespace(
                url=f"https://huggingface.co/datasets/{repo}/resolve/{version}/{path}",
                bytes=meta["size"],
                sha256=meta["lfs"]["oid"],
            ),
        )


def group(p, d):
    t = pq.read_table(
        p,
        columns=[
            "timestamp",
            "address",
            "dex",
            "coin",
            "liquidation_method",
            "price",
            "size",
        ],
        use_threads=False,
    ).to_pandas()
    m = t[t.dex.eq("hyperliquid") & t.coin.isin(COINS)].copy()
    assert len(m) and (m.liquidation_method.isin(("market", "backstop"))).all()
    assert (
        pd.to_datetime(m.timestamp, utc=True).dt.strftime("%Y-%m")
        == d.strftime("%Y-%m")
    ).all()
    m["key"] = tokenise(m.address).astype(object)
    m["backstop"] = m.liquidation_method.eq("backstop").astype(int)
    m["market"] = m.liquidation_method.eq("market").astype(int)
    m["notional"] = m.price.astype(float) * m["size"].astype(float)
    return m.groupby(["key", "coin"], as_index=False)[
        ["market", "backstop", "notional"]
    ].sum()


def reduce(x, m, c, tag):
    a = x[
        [
            "key",
            "primary",
            "liquidated",
            "small",
            "reconciled",
            "net",
            "volume",
            "paid",
            "listed",
            "maker_volume",
            "q_liquidated",
        ]
    ].copy()
    b = m[m.coin == c].drop(columns="coin")
    z = a.merge(b, on="key", how="outer", validate="1:1", indicator=True)
    for k in ("market", "backstop", "notional"):
        z[k] = z[k].fillna(0.0)
    z["count"] = z.market + z.backstop
    z["same"] = z["count"] == z.liquidated.fillna(0)
    z["any"] = z["count"] > 0
    primary = z[z.primary.eq(True)]
    out = []
    for group, g in (
        ("all", z),
        ("primary", primary),
        ("small", primary[primary.small.eq(True)]),
        ("flagged", primary[primary["any"]]),
        ("no_flag", primary[~primary["any"]]),
    ):
        out.append(
            dict(
                asset=c,
                period=tag,
                group=group,
                n=len(g),
                missing_from_fills=g["_merge"].eq("right_only").sum(),
                counts_disagree=(~g.same).sum(),
                markers=g.liquidated.sum(),
                market_rows=g.market.sum(),
                backstop_rows=g.backstop.sum(),
                marked_in_cycle=(g.q_liquidated > 0).sum(),
                distinct=(g["count"] > 0).sum(),
                backstop=(g.backstop > 0).sum(),
                market=(g.market > 0).sum(),
                notional=g.notional.sum(),
                positive=(g.net > 0).sum(),
                no_fees_positive=((g.net + g.paid) > 0).sum(),
                net=g.net.sum(),
                cash_mismatch=g.reconciled.eq(False).sum(),
                median_bp=(g.net / g.volume * 1e4).median() if len(g) else np.nan,
            )
        )
    return out


def run(download, months):
    meta = []
    records = []
    for d, item in links():
        tag = d.strftime("%Y-%m")
        p = OUT / f"risk_{tag}.parquet"
        info = OUT / f"risk_{tag}.json"
        parser = sha(ROOT / "public_risk.py")
        if not (
            p.exists()
            and info.exists()
            and json.loads(info.read_bytes()) == [item.sha256, parser, sha(p)]
        ):
            with tempfile.TemporaryDirectory(dir=OUT) as tmp:
                raw = Path(tmp) / "source"
                retrieve(item, raw)
                data = group(raw, d)
                data.to_parquet(p, index=False, compression="zstd")
                info.write_text(json.dumps([item.sha256, parser, sha(p)]))
        meta.append(
            dict(period=tag, url=item.url, bytes=item.bytes, sha256=item.sha256)
        )
        print("verified", tag, flush=True)
        if download:
            continue
        data = pd.read_parquet(p)
        for c in COINS:
            x = read_month(c, d)
            v = reduce(x, data, c, tag)
            records.extend(v)
            print(
                c,
                tag,
                [
                    (r["group"], int(r["counts_disagree"]), int(r["distinct"]))
                    for r in v
                ],
                flush=True,
            )
        if d.month >= months:
            break
    if len(meta) == 7:
        csv(pd.DataFrame(meta), SRC / "public_liquidations.csv")
    if len(records) == 70:
        csv(pd.DataFrame(records), T / "public_risk.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download", action="store_true")
    p.add_argument("--months", type=int, choices=range(1, 8), default=7)
    a = p.parse_args()
    run(a.download, a.months)
