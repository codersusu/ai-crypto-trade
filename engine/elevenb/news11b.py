"""USD-M short event diagnostic on prior-day pools. No portfolio or annualized returns.

Inputs: frozen Binance CMS timestamps from R3 (no text), R11 daily and hourly data.
Run with --plan to inspect eligibility only. --extract needs the original R3 archive.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine/eleven'))
from base11 import Day, Signals, IN, read, sha

OUT = ROOT / 'results/round11b'
INPUT = OUT / 'news_input.csv'
TIERS = ('front', 'outer', 'outside', 'thin')
NOTIONAL = 30.
MARKERS = '04750b09ea7d795fed9e96131d73cb16face9c7f4ba326de49fad02c8fe69358'
PLAN = 'ec81cbfaaea3f4f324de65a85799119fa4878d7946c7b2cb4bd5fccae19d255a'
R3 = {
    'events.csv': 'f118f42ec90b79b8e703f4b3b8c4b6efbe67cf4ad50f135fb5c1c015bffe47ad',
    'details.csv': '92feee03342dd2b8df5ff62cc38f289581818ad6a59c4a5bd6c856ebe316a2d7',
    'eligible_short.csv': 'a659ae5447cd7389fc3e09a1a3622697145cd9a6d6e1409dbdf043de66a6597f',
}


def archive(path, url, digest):
    with gzip.open(path, 'rb') as f:
        info = json.loads(f.readline())
        raw = f.read()
    assert info['url'] == url
    assert info['sha256'] == digest == hashlib.sha256(raw).hexdigest()
    return json.loads(raw)['data']


def extract(directory):
    """Check releaseDate, titles and available detail metadata against cached official responses."""
    for name, digest in R3.items():
        assert sha(directory / name) == digest
    markers = read(directory / 'events.csv')
    markers = markers[(markers.match == 0) & markers.family.isin(['DROP', 'RISK'])]
    meta = read(directory / 'details.csv')
    old = read(directory / 'eligible_short.csv')
    eligible = set(old[old.match == 0].eid)
    rows = markers.merge(meta, on='source', how='left', validate='m:1')
    index = {}
    for category in (161, 49):
        pages = read(directory / f'cat{category}_sources.csv')
        for n, page in enumerate(pages.itertuples(), start=1):
            obj = archive(directory / f'cache/news_{category}_{n:03}.gz', page.url, page.sha256)
            catalog = next(a for a in obj['catalogs'] if a['catalogId'] == category)
            for article in catalog['articles']:
                index.setdefault(article['code'], (category, article))
    result = []
    for a in rows.itertuples():
        category, article = index[a.source]
        assert category == {'DROP': 161, 'RISK': 49}[a.family]
        assert a.time == a.published == article['releaseDate']
        title = article['title'].strip()
        assert a.symbol in title and hashlib.sha256(title.encode()).hexdigest() == a.title_sha256
        missing = pd.isna(a.publishDate)
        updated = same = False
        difference = None
        if not missing:
            detail = archive(directory / f'cache/detail/{a.source}.gz', a.detail_url, a.sha256)
            assert detail['code'] == a.source and detail['publishDate'] == a.publishDate
            updated = bool(detail.get('lastUpdateTime'))
            same = title == detail['title'].strip()
            difference = int(a.time - a.publishDate)
            assert same == a.same_title and updated == bool(a.lastUpdateTime)
            assert difference >= 0
        result.append(dict(eid=a.eid, release_ms=int(a.time), symbol=a.symbol, family=a.family,
                           source=a.source, url=a.url, missing_detail=missing, updated=updated,
                           same_title=same, release_minus_detail_ms=difference, r3_candidate=a.eid in eligible))
    table = pd.DataFrame(result)
    table['release_minus_detail_ms'] = table.release_minus_detail_ms.astype('Int64')
    assert hashlib.sha256(table.to_csv(index=False).encode()).hexdigest() == MARKERS
    table.to_csv(INPUT, index=False)
    print('Exported markers', len(table), 'independent announcements', table.source.nunique())


def plan(m):
    # Rebuild the full R11 cross-section before joining announcement symbols.
    s = Signals(m)
    assert sha(INPUT) == MARKERS
    inputs = read(INPUT)
    assert len(inputs) == 306 and inputs.source.nunique() == 67
    assert not inputs.duplicated(['symbol', 'source']).any()
    assert (inputs.groupby('source').release_ms.nunique() == 1).all()
    assert (inputs.groupby('source').family.nunique() == 1).all()
    decisions = []
    for a in inputs.itertuples():
        time = pd.Timestamp(a.release_ms, unit='ms')
        prior = m.date.get_loc(time.normalize()) - 1
        assert prior >= 0
        j = np.flatnonzero((m.roots == a.symbol) & m.valid[prior])
        assert len(j) <= 1
        if not len(j):
            continue
        j = int(j[0])
        tier = [k for k in TIERS if s.tiers[k][prior, j]]
        if not tier:
            continue
        assert len(tier) == 1
        # The next whole hour is entirely reserved for processing. No partial bar.
        entry = (time.ceil('h') - m.date[0]) // pd.Timedelta('1h') + 1
        assert time + pd.Timedelta('1h') <= m.datehour(entry)
        strict = (not a.missing_detail) and a.same_title and (not a.updated)
        decisions.append(dict(eid=a.eid, source=a.source, family=a.family, symbol=a.symbol,
                              listed=m.symbols[j], id=j, prior_utc=str(m.date[prior].date()),
                              pool=tier[0], rank=int(s.rank[prior, j]) or None, strict=strict,
                              legacy=a.r3_candidate, release_ms=a.release_ms, entry_hour=int(entry),
                              exit_hour=int(entry + 24), complete=entry + 24 < m.t * 24))
    q = pd.DataFrame(decisions)
    q['rank'] = q['rank'].astype('Int64')
    assert hashlib.sha256(q.to_csv(index=False).encode()).hexdigest() == PLAN
    z = q[q.pool == 'outside']
    assert (len(z), z.source.nunique(), z.strict.sum(), z.legacy.sum()) == (43, 28, 40, 34)
    print(q.groupby(['pool', 'family']).agg(n=('eid', 'size'), sources=('source', 'nunique'),
                                             strict=('strict', 'sum'), complete=('complete', 'sum')))
    return q

def windows(m, q):
    """Keep the two adjacent bars at either end only. No full hourly panel."""
    j = q.id.to_numpy(dtype=int)
    start, stop = q.entry_hour.to_numpy(), q.exit_hour.to_numpy()
    # Frozen releases all trade after UTC 03, outside R11's 01/02 reconciled windows.
    assert q.complete.all() and (start % 24 >= 4).all() and (stop == start + 24).all()
    clocks = np.column_stack((start - 1, start, stop - 1, stop))
    row = m.addr[clocks // 24, j[:, None]]
    address = row * 24 + clocks % 24

    def field(key):
        value = np.ascontiguousarray(data[key][:, address.ravel()].T).view('<f8').reshape(row.shape)
        value[row < 0] = np.nan
        return value

    with np.load(IN / 'hours.npz') as data:
        quote, volume, last, mark = map(field, ('quote', 'volume', 'last', 'mc'))

    day, end = start // 24, stop // 24
    minimum, step, maximum = m.rule[j].T
    values = dict(entry_utc=m.datehour(start), exit_utc=m.datehour(stop),
                  minimum=np.maximum(minimum, 5.), step=step, max_qty=maximum)
    for name, d, k in [('entry', day, 1), ('exit', end, 3)]:
        cap = np.minimum(volume[:, k-1], volume[:, k])
        ok = np.isfinite(cap) & (volume[:, k] > 0) & (quote[:, k] > 0)
        values[name + '_px'] = np.divide(quote[:, k], volume[:, k], out=np.full(len(q), np.nan), where=ok)
        values[name + '_cap'] = np.nan_to_num(cap) * .0001
        values[name + '_ref'] = last[:, k-1]
        values[name + '_adv'] = m.adv[d, j]
        values[name + '_room'] = np.minimum(.0002 * m.adv[d, j], maximum * m.open[d, j])
    # Exactly one day apart. A first missing day while in the trade is an R11 forced mark.
    gone = ~m.valid[end, j]
    marked = np.where(gone, m.mark[day, j], mark[:, 3])
    values['fallback_px'] = np.where(marked > 0, marked, m.mark[np.where(gone, day, end), j])
    values['gone'] = gone
    e = m.pay
    clock = e.day.astype('i8') * 24 + e.hour
    counts, estimates, funding = [], [], []
    for asset, lo, hi in zip(j, start, np.where(gone, day * 24 + 23, stop)):
        use = (e.asset == asset) & (clock > lo) & (clock <= hi)
        funding.append(np.sum(e.rate[use] * e.settle[use]))
        counts.append(use.sum())
        estimates.append((e.estimate[use] != 0).sum())
    values.update(settlements=counts, estimates=estimates, carry_per_unit=funding)
    return pd.concat([q, pd.DataFrame(values)], axis=1)


def evaluate(x):
    """R11 Label.path short. Capacity is a separate feasibility check, never an ex-post filter."""
    live = x.entry_px > 0
    gone = live & x.gone
    blocked = live & ~gone & ~(x.exit_px > 0)
    forced = gone | blocked
    terminal = x.exit_px.where(~forced, x.fallback_px)
    mult = (terminal / x.entry_px).where(live, 1.)
    assert np.isfinite(mult).all() and (mult > 0).all()
    fund = (x.carry_per_unit / x.entry_px).where(live, 0.)

    def rate(adv, size):
        return .0012 * (1. + np.minimum(1., 45. * np.sqrt(size / adv.fillna(0.).clip(lower=1.))))

    fee = (rate(x.entry_adv, NOTIONAL) + mult *
           rate(x.exit_adv, NOTIONAL * mult).where(~forced, .05)).where(live, 0.)
    # Round the target using the last completed bar. Reduce-only exits have no minimum.
    qty = (np.floor(NOTIONAL / x.entry_ref / x.step + 1.e-8) * x.step).where(x.entry_ref > 0, 0.)
    meaningful = (qty > 0) & (qty * x.entry_ref >= x.minimum - 1.e-8) & (qty * x.entry_px >= x.minimum - 1.e-8)
    hour_in = (qty > 0) & (qty <= x.entry_cap + 1.e-8)
    hour_out = (qty > 0) & (qty <= x.exit_cap + 1.e-8)
    entry_ok = (live & meaningful & hour_in & (qty <= x.max_qty + 1.e-8) &
                (qty <= x.entry_room / x.entry_ref + 1.e-8))
    exit_ok = (live & ~forced & hour_out & (x.exit_ref > 0) & (qty <= x.max_qty + 1.e-8) &
               (qty <= .0002 * x.exit_adv / x.exit_ref + 1.e-8) &
               (qty * x.exit_ref <= x.exit_room + 1.e-7))
    return x.assign(unavailable=~live, delist=gone, unresolved=blocked,
                    raw=1.-mult, fee=fee, fund=fund, net=1.-mult-fee+fund, target_qty=qty,
                    minimum_ok=meaningful, hour_in_ok=hour_in, hour_out_ok=hour_out,
                    entry_ok=entry_ok, exit_ok=exit_ok, both=entry_ok & exit_ok)


def aggregate(events):
    # A source cannot be split across dates, family or strictness. Equal source weight per tier.
    assert (events.groupby('source')[['release_ms', 'family', 'strict']].nunique() == 1).all().all()
    keys = ['pool', 'source', 'family', 'release_ms', 'strict']
    costs = ['raw', 'fee', 'fund', 'net']
    counts = ['unavailable', 'delist', 'unresolved', 'settlements', 'estimates',
              'minimum_ok', 'hour_in_ok', 'hour_out_ok', 'entry_ok', 'exit_ok', 'both']
    stats = {k: (k, 'mean') for k in costs} | {k: (k, 'sum') for k in counts}
    clusters = events.groupby(keys, as_index=False).agg(events=('eid', 'size'), **stats)
    rows = []
    for pool in TIERS:
        for sample in ['all', 'strict']:
            for family in ['all', 'DROP', 'RISK']:
                def select(x):
                    a = x[x.pool == pool]
                    if sample == 'strict':
                        a = a[a.strict]
                    return a if family == 'all' else a[a.family == family]
                a, b = select(events), select(clusters)
                assert a.source.nunique() == len(b) and len(a) == b.events.sum()
                lo = hi = np.nan
                if len(b) >= 2:
                    rng = np.random.default_rng(110729)
                    means = rng.choice(b.net.to_numpy(), (5000, len(b))).mean(axis=1)
                    lo, hi = np.quantile(means, [.025, .975])
                rows.append(dict(pool=pool, sample=sample, family=family, events=len(a), sources=len(b),
                                 symbols=a.symbol.nunique(), legacy=a.legacy.sum(),
                                 **{k: b[k].sum() for k in counts}, **{k: b[k].mean() for k in costs},
                                 net_lo=lo, net_hi=hi, median=b.net.median(),
                                 win=(b.net > 0).mean(), event_net=a.net.mean()))
    return clusters, pd.DataFrame(rows)


def verify():
    """Offline check of published rows, with neither archive nor market downloads."""
    assert sha(INPUT) == MARKERS
    q = read(OUT / 'news_events.csv')
    plan_fields = q.loc[:, :'complete'].copy()
    plan_fields['rank'] = plan_fields['rank'].astype('Int64')
    assert hashlib.sha256(plan_fields.to_csv(index=False).encode()).hexdigest() == PLAN
    archive = read(INPUT).set_index('eid').loc[q.eid].reset_index()
    keys = ['eid', 'family', 'symbol', 'source', 'release_ms']
    pd.testing.assert_frame_equal(archive[keys], q[keys])
    np.testing.assert_array_equal(q.strict, ~archive.missing_detail & archive.same_title & ~archive.updated)
    announced = pd.to_datetime(q.release_ms, unit='ms')
    entry = announced.dt.ceil('h') + pd.Timedelta('1h')
    np.testing.assert_array_equal(pd.to_datetime(q.prior_utc), announced.dt.normalize() - pd.Timedelta('1d'))
    np.testing.assert_array_equal(pd.to_datetime(q.entry_utc), entry)
    np.testing.assert_array_equal(pd.to_datetime(q.exit_utc), entry + pd.Timedelta('1d'))
    assert q.complete.all() and q.eid.is_unique
    pd.testing.assert_frame_equal(evaluate(q.loc[:, :'carry_per_unit']), q)
    for name, frame in zip(['clusters', 'summary'], aggregate(q)):
        pd.testing.assert_frame_equal(frame, read(OUT / f'news_{name}.csv'))
    print('Verified published news diagnostics', len(q), 'events on', q.source.nunique(), 'announcements')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--extract', type=Path, help='Rebuild news_input.csv from the original R3 archive')
    mode.add_argument('--plan', action='store_true', help='Check frozen eligibility without processing outcomes')
    mode.add_argument('--verify', action='store_true', help='Audit published CSVs only')
    args = parser.parse_args()
    if args.extract:
        return extract(args.extract)
    if args.verify:
        return verify()
    m = Day()
    q = plan(m)
    if args.plan:
        return
    events = evaluate(windows(m, q))
    clusters, summary = aggregate(events)
    for label, frame in [('events', events), ('clusters', clusters), ('summary', summary)]:
        frame.to_csv(OUT / f'news_{label}.csv', index=False)
    verify()


if __name__ == '__main__':
    main()
