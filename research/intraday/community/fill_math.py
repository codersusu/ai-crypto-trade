"""Anonymous daily sufficient statistics from actual native perpetual executions.

No forward-looking duration filter enters vote construction. No wallet-level
fields, keyed joins or high-frequency votes are exported to the repository.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from public_fills import COINS, tokenise, epoch_ms

DAY = 86400000
SCALE = 100_000_000
QUAL_MIN = 15 * 60000
QUAL_MAX = 240 * 60000
BANDS = ("top", "bottom", "all")
COLS = (
    "coin dex price size side timestamp realized_pnl fee fee_token address crossed "
    "start_position builder_fee liquidation_method"
).split()
STAT = (
    "cash realized volume paid builder maker_volume maker_fees listed fluid opposite "
    "liquidated events"
).split()
EDGES = (
    "first",
    "last",
    "signed",
    "volume",
    "paid",
    "listed",
    "realized",
    "fluid",
    "liquidated",
)
QUAL = (
    "q_n",
    "q_cash",
    "q_paid",
    "q_listed",
    "q_funding",
    "q_volume",
    "q_liquidated",
    "q_win",
    "q_under",
    "q_over",
)


def read(path):
    t = pq.read_table(
        path,
        columns=COLS,
        read_dictionary=["address", "coin", "side"],
        use_threads=False,
    )
    rows = len(t)
    select = pc.is_in(t["coin"], value_set=pa.array(COINS))
    t = t.filter(select).combine_chunks()
    assert len(t)
    assert pc.all(pc.equal(t["dex"], "hyperliquid")).as_py()
    assert pc.all(pc.equal(t["fee_token"], "USDC")).as_py()
    return t, rows


def lots(x):
    v = np.rint(x * SCALE).astype("i8")
    assert np.max(np.abs(v / SCALE - x), initial=0) < 1e-10
    return v


def extract(t, c, d):
    sub = t.filter(pc.equal(t["coin"], c)).combine_chunks()
    assert len(sub)

    def numbers(k):
        a = sub[k].cast(pa.float64())
        if k == "builder_fee":
            a = pc.fill_null(a, 0.0)
        x = a.to_numpy()
        assert np.isfinite(x).all()
        return x

    who = sub["address"].chunk(0)
    if not pa.types.is_dictionary(who.type):
        who = who.dictionary_encode()
    raw = who.indices.to_numpy()
    keys, owner = np.unique(raw, return_inverse=True)
    hh = tokenise(who.dictionary.take(pa.array(keys)).to_pylist())
    assert len(hh) == len(np.unique(hh))
    direction = pc.equal(sub["side"], "buy").to_numpy()
    assert (direction | pc.equal(sub["side"], "sell").to_numpy()).all()
    active = sub["crossed"].to_numpy()
    assert active.dtype == bool
    stamp = (
        sub["timestamp"].cast(pa.timestamp("ms", tz="UTC")).cast(pa.int64()).to_numpy()
    )
    valid = (stamp >= epoch_ms(d)) & (stamp < epoch_ms(d) + DAY)
    assert valid.all(), (str(d), c, int((~valid).sum()), stamp.min(), stamp.max())
    price = numbers("price")
    quantity = np.where(direction, 1, -1) * lots(numbers("size"))
    assert (price > 0).all() and (quantity != 0).all()
    rec = dict(
        time=stamp,
        prev=lots(numbers("start_position")),
        qty=quantity,
        price=price,
        reported=numbers("realized_pnl"),
        fee=numbers("fee"),
        builder=numbers("builder_fee"),
        crossed=active,
        liquidated=pc.is_valid(sub["liquidation_method"]).to_numpy(),
    )
    # No sorting by a future fill price or result. Preserve file order within a millisecond.
    j = np.lexsort((stamp, owner))
    a = {k: v[j] for k, v in rec.items()}
    a.update(owner=owner[j], keys=hh)
    return a


def segmented_sum(q, starts):
    tick = q.cumsum()
    adjust = np.r_[0, tick[starts[1:] - 1]]
    return tick - np.repeat(adjust, np.diff(np.r_[starts, len(q)]))


def charge_view(t, quantity, rate):
    """For a flat-to-flat leg, income = sum_i delta_qty_i * cum(funding_price up to i).
    For an unclosed portfolio subtract terminal units × full-month cum(funding_price).
    """
    when = rate.ms.to_numpy("i8")
    acc = np.r_[0.0, np.cumsum(rate.rate.to_numpy() * rate.oracle.to_numpy())]
    here = acc[np.searchsorted(when, t, "right")]
    rev = acc[np.searchsorted(when, t, "left")]
    return quantity / SCALE * here, quantity / SCALE * (rev - here)


def charges(x, rate):
    q = x["qty"] / SCALE
    value = q * x["price"]
    fee = x["fee"]
    gross = np.abs(value)
    maker = ~x["crossed"]
    cash = -value
    flow, opposite = charge_view(x["time"], x["qty"], rate)
    return dict(
        cash=cash,
        realized=x["reported"],
        volume=gross,
        paid=fee,
        builder=x["builder"],
        maker_volume=gross * maker,
        maker_fees=fee * maker,
        listed=gross * np.where(maker, 1.5, 4.5) / 1e4,
        fluid=flow,
        opposite=opposite,
        liquidated=x["liquidated"].astype("i4"),
        events=np.ones(len(q), "i4"),
    )


def begin_end(keys):
    begins = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    return begins, np.r_[begins[1:], len(keys)] - 1


def aggregate(x, rate):
    user = x["owner"]
    n = len(x["keys"])
    pre, qty, t = x["prev"], x["qty"], x["time"]
    post = pre + qty
    start, last = begin_end(user)
    assert np.array_equal(user[start], np.arange(n))
    broken = pre != np.roll(post, 1)
    broken[start] = False
    flip = np.sign(pre) * np.sign(post) < 0
    a = charges(x, rate)

    def add(v):
        return np.add.reduceat(v, start)

    values = {k: add(v) for k, v in a.items()}
    first, final = pre[start], post[last]
    d = pd.DataFrame(
        dict(
            key=x["keys"],
            before=first,
            after=final,
            change=add(qty),
            breaks=add(broken),
            flips=add(flip),
            **values,
        )
    )
    # Restrict the classification to unbroken single-direction zero-to-zero episodes.
    cut = broken | (pre == 0)
    cut[start] = True
    opens = np.flatnonzero(cut)
    closes = np.r_[opens[1:], len(t)] - 1
    owner = user[opens]
    length = t[closes] - t[opens]
    continuous = (np.add.reduceat(flip, opens) == 0) & (
        np.add.reduceat(broken, opens) == 0
    )
    assert (length >= 0).all()
    complete = (pre[opens] == 0) & (post[closes] == 0) & continuous
    under = complete & (length < QUAL_MIN)
    over = complete & (length > QUAL_MAX)
    choose = complete & ~(under | over)

    def group(b):
        return np.bincount(owner, weights=b, minlength=n)

    stats = {
        k: np.add.reduceat(a[k], opens)
        for k in ("cash", "volume", "realized", "paid", "listed", "fluid", "liquidated")
    }
    net = stats["cash"] - stats["paid"] + stats["fluid"]
    d["q_n"] = group(choose)
    d["q_cash"] = group(choose * stats["cash"])
    d["q_paid"] = group(choose * stats["paid"])
    d["q_listed"] = group(choose * stats["listed"])
    d["q_funding"] = group(choose * stats["fluid"])
    d["q_volume"] = group(choose * stats["volume"])
    d["q_liquidated"] = group(choose * stats["liquidated"])
    d["q_win"] = group(choose & (net > 0))
    d["q_under"] = group(under)
    d["q_over"] = group(over)
    origin = int(t.min() // DAY * DAY)
    late = (
        (pre[opens] == 0)
        & (post[closes] != 0)
        & continuous
        & (t[opens] >= origin + DAY - QUAL_MAX)
    )
    early = (
        (pre[opens] != 0)
        & (post[closes] == 0)
        & continuous
        & (t[closes] < origin + QUAL_MAX)
    )

    def edge(mask, sign):
        ix = np.flatnonzero(mask)
        z = pd.DataFrame(
            dict(
                key=x["keys"][owner[ix]],
                side=sign,
                first=t[opens[ix]],
                last=t[closes[ix]],
                signed=post[closes[ix]] if sign == 1 else pre[opens[ix]],
                **{k: b[ix] for k, b in stats.items()},
            )
        )
        assert not z.key.duplicated().any()
        return z

    late = late & (closes == last[owner])
    early = early & (opens == start[owner])
    boundary = pd.concat([edge(early, -1), edge(late, 1)], ignore_index=True)
    valid = d.breaks.eq(0)
    assert (d.change[valid] == d.after[valid] - d.before[valid]).all()
    info = dict(
        rows=len(t),
        accounts=n,
        first=int(t.min()),
        last=int(t.max()),
        broken=int(broken.sum()),
        misordered_users=int((~valid).sum()),
        flips=int(flip.sum()),
        qual=int(choose.sum()),
        truncated_left=int((first != 0).sum()),
        truncated_right=int((final != 0).sum()),
        tied=int(np.sum((np.diff(t) == 0) & (np.diff(user) == 0))),
        open_qual_error=float(
            np.abs((stats["cash"] - stats["realized"])[choose]).max(initial=0)
        ),
        **{
            k: v.sum()
            for k, v in values.items()
            if k not in ("fluid", "opposite", "events")
        },
    )
    return d, boundary, info


def stitch(a, b):
    if a.empty or b.empty:
        return pd.DataFrame()
    m = a[a.side == 1].merge(
        b[b.side == -1], on="key", validate="1:1", suffixes=("_a", "_b")
    )
    m = m[m.signed_a.eq(m.signed_b)]
    span = m.last_b - m.first_a
    valid = (span >= QUAL_MIN) & (span <= QUAL_MAX)
    m = m[valid]

    def total(k):
        return m[k + "_a"] + m[k + "_b"]

    cash = total("cash")
    cost = total("paid")
    funding = total("fluid")
    return pd.DataFrame(
        dict(
            key=m.key,
            q_n=1,
            q_cash=cash,
            q_paid=cost,
            q_listed=total("listed"),
            q_funding=funding,
            q_volume=total("volume"),
            q_liquidated=total("liquidated"),
            q_win=(cash - cost + funding) > 0,
        )
    )


def votes(x, status, d):
    """No future positions, PnL or holding periods. Use only signed prints to date."""
    answer = np.zeros((len(BANDS), 1440, 2), "i4")
    if status.empty:
        return answer
    index = pd.Index(status.key).get_indexer(x["keys"])
    keep = index[x["owner"]] >= 0
    if not keep.any():
        return answer
    which = index[x["owner"][keep]]
    q = x["qty"][keep]
    minute = (x["time"][keep] - epoch_ms(d)) // 60000
    starts, _ = begin_end(which)
    pos = segmented_sum(q, starts) - q + status.balance.to_numpy()[which]
    opened = pos == 0
    pairs = which[opened] * 1440 + minute[opened]
    _, first = np.unique(pairs, return_index=True)
    ids = which[opened][first]
    buys = q[opened][first] > 0
    t = minute[opened][first]
    for j, k in enumerate(BANDS):
        use = np.ones(len(ids), bool) if k == "all" else status[k].to_numpy(bool)[ids]
        np.add.at(answer[j], (t[use], (~buys[use]).astype(int)), 1)
    return answer
