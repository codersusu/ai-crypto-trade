"""Monthly first-day passive fill diagnostics. Do not treat as executable accounts."""

from __future__ import annotations

import argparse
from datetime import date
import json
import numpy as np
import pandas as pd
from market import csv
from public_data import T, SRC
from quotes import ROOT, arrays, sha, stem, targets, epoch_ms
from queue_data import AT2, files, snapshots


def threshold(s, d):
    if s == "BTCUSDT" and d >= date(2026, 4, 15):
        return 50.0
    if d >= date(2023, 11, 2):
        if s == "BTCUSDT":
            return 100.0
        if s == "ETHUSDT":
            return 20.0
    if d >= date(2023, 11, 22) and s in ("LINKUSDT", "ETCUSDT", "BCHUSDT", "LTCUSDT"):
        return 20.0
    return 5.0


def read(day, s):
    data, meta = files(day, s)
    info = json.loads(meta.read_text())
    assert info["parsed"] == sha(data) and info["parser"] == sha(ROOT / "queuescan.cpp")
    root = stem(info["provider"], day, s).with_suffix(".zst")
    assert info["snapshot"] == sha(root)
    a, decision = arrays(root)
    return info, a, decision, np.load(data)["flow"]


def multiples(amount, step):
    return np.floor(amount / step + 1e-10).astype("i8")


def prices(a, day, second):
    n = np.asarray(second, dtype="i8")
    q = a[np.minimum(n // 60, 1439), np.where(n % 60 == 0, 0, n % 60 + 2)]
    age = epoch_ms(day) * 1000 + n * 1_000_000 - q[:, 0]
    return q, (age >= 0) & (age <= 5.0e6) & (n < 86400)


def model(day, s, a, decision, z, step, usd, strict):
    """Keep ignored, missed, partial, fully filled and rejected amounts distinct."""
    req, good, reject, order = snapshots(day, a, decision, step)
    side = np.tile([1, -1], 1440)
    minute = np.repeat(np.arange(1440), 2)
    minimum = threshold(s, day)
    quantity = multiples(usd / np.where(order > 0, order, 1.0), step)
    desired = quantity * step
    eligible = good & (quantity > 0) & (desired * order >= minimum - 1.0e-8)
    post = eligible & ~reject
    joined = z[:, 1] if strict else z[:, 1] + np.maximum(z[:, 0] - req[:, 1], 0.0)
    obtained = np.where(post, np.minimum(multiples(joined, step), quantity), 0)
    nonzero = post & (obtained > 0)
    full = post & (obtained == quantity)
    left = quantity - obtained
    a2 = a[:, AT2]
    two = np.repeat(a2, 2, axis=0)
    mid2 = (two[:, 2] + two[:, 4]) * 0.5
    ioc = two[np.arange(len(side)), np.where(side == 1, 4, 2)]
    ioc_qty = two[np.arange(len(side)), np.where(side == 1, 5, 3)]
    ahead, available = prices(a, day, minute * 60 + 62)
    next_mid = (ahead[:, 2] + ahead[:, 4]) * 0.5
    late = ahead[np.arange(len(side)), np.where(side == 1, 4, 2)]
    late_qty = ahead[np.arange(len(side)), np.where(side == 1, 5, 3)]
    first = z[:, 3 if strict else 2]
    assert np.all(first[nonzero] > 0)
    future, later_ok = prices(
        a, day, minute * 60 + 60 + np.ceil(first / 1.0e6).astype(int)
    )
    fair = (future[:, 2] + future[:, 4]) * 0.5
    weight = obtained / np.maximum(quantity, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        change = side * (next_mid / mid2 - 1.0) * 10000
        after = side * (fair / order - 1.0) * 10000
        base = side * (ioc / mid2 - 1.0) * 10000
        immediate = base + 5 * ioc / mid2
        paid = (side * (order - mid2) * 1e4 + 2 * order) / mid2
        chase = (side * (late - mid2) * 1e4 + 5 * late) / mid2
        mixed = weight * paid + (1 - weight) * chase
    return dict(
        order=order,
        minutes=minute,
        side=side,
        good=good,
        reject=reject,
        post=post,
        eligible=eligible,
        nonzero=nonzero,
        full=full,
        obtained=obtained,
        quantity=quantity,
        first=first,
        desired=desired,
        mid2=mid2,
        ioc=ioc,
        ioc_qty=ioc_qty,
        late=late,
        late_qty=late_qty,
        left=left * step,
        change=change,
        available=available,
        after=after,
        later_ok=later_ok,
        immediate=immediate,
        paid=paid,
        mixed=mixed,
        base=base,
        weight=weight,
        dust=(left > 0) & (left * step * late < minimum - 1.0e-8),
    )


def stats(x, depth, mask):
    include = mask & x["eligible"]
    tried = include & x["post"]
    filled = include & x["nonzero"]
    full = include & x["full"]
    take = include & (x["ioc_qty"] * depth + 1.0e-12 >= x["desired"])
    chase = x["available"] & ~x["dust"] & (x["late_qty"] * depth + 1.0e-12 >= x["left"])
    compare = take & (full | chase)
    touched = filled & x["later_ok"]

    def agg(v, k, name):
        return {name + "_n": int(k.sum()), name + "_sum": float(v[k].sum())}

    return dict(
        attempts=int(mask.sum()),
        stale=int((mask & ~x["good"]).sum()),
        minimum=int((mask & x["good"] & ~include).sum()),
        eligible=int(include.sum()),
        rejected=int((include & x["reject"]).sum()),
        posted=int(tried.sum()),
        filled=int(filled.sum()),
        complete=int(full.sum()),
        partial=int((filled & ~full).sum()),
        blank=int((tried & ~filled).sum()),
        volume_share_sum=float(x["weight"][include].sum()),
        ioc=int(take.sum()),
        residual_small=int((include & x["dust"] & x["available"]).sum()),
        paired=int(compare.sum()),
        chased=int((compare & ~full).sum()),
        **agg(x["after"], touched, "mark_after"),
        **agg(x["change"], filled & x["available"], "move_fill"),
        **agg(x["change"], tried & ~filled & x["available"], "move_miss"),
        **agg(x["first"] * 1e-6 - 2, filled, "wait"),
        **agg(x["base"], take, "cross"),
        **agg(x["immediate"], compare, "direct"),
        **agg(x["mixed"], compare, "post_then_cross"),
        **agg(x["immediate"] - x["mixed"], compare, "saved"),
        **agg(x["immediate"] - x["mixed"], compare & ~full, "saved_miss"),
    )


def summarize(frame, groups):
    keys = ["model", "amount", "depth"]
    agg = frame.groupby(groups + keys, sort=True).sum(numeric_only=True).reset_index()

    def fraction(a, b):
        return agg[a] / agg[b].replace(0, np.nan)

    use = agg[
        groups
        + keys
        + "attempts stale minimum eligible rejected posted filled complete partial blank paired chased residual_small".split()
    ].copy()
    for a, b, n in [
        ("rejected", "eligible", "reject_pct"),
        ("filled", "posted", "fill_given_post"),
        ("complete", "eligible", "complete_rate"),
        ("volume_share_sum", "eligible", "mean_filled_share"),
        ("ioc", "eligible", "direct_rate"),
        ("paired", "eligible", "paired_rate"),
    ]:
        use[n] = fraction(a, b)
    for k in (
        "mark_after",
        "move_fill",
        "move_miss",
        "wait",
        "cross",
        "direct",
        "post_then_cross",
        "saved",
        "saved_miss",
    ):
        use[k + "_n"] = agg[k + "_n"]
        use[k + ("_seconds" if k == "wait" else "_bp")] = fraction(k + "_sum", k + "_n")
    return use


def run(limit=None):
    outputs = []
    manifest = []
    for provider in ("rank", "td"):
        for i, (day, s, group) in enumerate(targets(provider)):
            if limit and i >= limit:
                break
            if limit and not files(day, s)[1].exists():
                continue
            rec, a, y, z = read(day, s)
            manifest.append(rec)
            assert rec["group"] == group and rec["symbol"] == s
            segment = (
                "late"
                if day >= date(2025, 1, 1)
                else "validation"
                if day.year == 2024
                else "early"
            )
            for usd in (50.0, 150.0):
                for strict in (True, False):
                    x = model(day, s, a, y, z, rec["step"], usd, strict)
                    for depth in (1.0, 0.5):
                        tag = dict(
                            group=s[:3] if provider == "td" else f"rank_{group}",
                            period=segment,
                            day=str(day),
                            symbol=s,
                            depth=depth,
                            amount=usd,
                            model="through" if strict else "visible",
                        )
                        outputs.append({**tag, **stats(x, depth, np.ones(2880, bool))})
            if (i + 1) % 50 == 0:
                print(provider, i + 1, flush=True)
    data = pd.DataFrame(outputs)
    for name in ("eligible", "posted", "filled", "complete", "blank", "paired"):
        assert data[name].ge(0).all()
    assert (data.attempts == data.eligible + data.stale + data.minimum).all()
    assert (data.eligible == data.rejected + data.posted).all()
    assert (data.posted == data.complete + data.partial + data.blank).all()
    totals = summarize(data.drop(columns=["day", "symbol"]), ["group"])
    if limit:
        print(
            totals.query("amount==150 and model=='visible' and depth==1")
            .iloc[:, :10]
            .to_string(index=False)
        )
        return
    assert len(data) == 8 * 355 and len(manifest) == 355
    csv(pd.DataFrame(manifest), SRC / "maker_flows.csv.gz")
    csv(data, T / "maker_days.csv.gz")
    csv(totals, T / "maker.csv")
    csv(summarize(data, ["group", "period"]), T / "maker_periods.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", type=int)
    run(p.parse_args().probe)
