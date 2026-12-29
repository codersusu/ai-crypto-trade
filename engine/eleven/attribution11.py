"""Independent check of the headline pre-heat long trades, after the full offline replay.

Reuse the frozen execution engine for raw fills only. Reconstruct the UTC calendar,
ranks, event labels and each position's cash movements directly from input arrays.
No capture, trace, daily funding accumulator, or report functions are used.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from engine11 import X, load_engine

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'research' / 'data11' / 'inputs'
OUTPUT = ROOT / 'results' / 'round11'


def inspect_ranks(rows, calendar):
    symbols = pd.Index(calendar['symbols'])
    dates = pd.DatetimeIndex(calendar['days'])
    contracts = symbols.get_indexer(rows.symbol)
    t = rows.hour.to_numpy(dtype=np.int64)
    assert (contracts >= 0).all()
    assert (dates[0] + pd.to_timedelta(t, unit='h') == pd.to_datetime(rows.trigger_utc)).all()
    assert not rows.duplicated(['hour', 'symbol']).any()

    cells = calendar['cells']
    shape = (len(dates), len(symbols))
    amount = np.zeros(shape)
    amount.flat[cells] = calendar['quote']
    rank = pd.DataFrame(amount).rank(ascending=False, method='first', axis=1).to_numpy()
    day = t // 24
    assert day.min() >= 7 and day.max() + 6 < len(dates)
    for lag in range(1, 8):
        assert (amount[day - lag, contracts] > 0).all()
        assert (rank[day - lag, contracts] > 72).all()

    # Match the common daily opportunity set. A hot day already in progress
    # cannot count as an advance discovery, even if its volume is not yet final.
    hot = np.array([rank[day + offset, contracts] <= 36 for offset in range(7)])
    first = day + hot.argmax(axis=0)
    before = (hot.sum(axis=0) >= 2) & (first * 24 > t + 1)
    np.testing.assert_array_equal(rows.before_day.to_numpy(), before)
    np.testing.assert_array_equal(rows.first_day.notna().to_numpy(), before)
    np.testing.assert_array_equal(dates[first[before]].strftime('%Y-%m-%d').to_numpy(),
                                  rows.first_day[before].to_numpy())

    # Sum 24 actual hourly bars at every observed cut. Missing reports add
    # no volume for this rank check and can never produce synthetic fills.
    address = np.full(shape, -1, dtype=np.int32)
    address.flat[cells] = np.arange(len(cells))
    with np.load(INPUT / 'hours.npz') as data:
        hourly = np.ascontiguousarray(data['quote'].T).view('<f8').reshape(-1, 24)
    hourly = np.nan_to_num(hourly)
    rolling = np.zeros(len(rows), dtype=int)
    for d, group in rows.groupby(day):
        two_days = np.zeros((len(symbols), 48))
        for index, start in [(d - 1, 0), (d, 24)]:
            active = address[index] >= 0
            two_days[active, start:start + 24] = hourly[address[index, active]]
        for cut, part in group.groupby(group.hour % 24):
            volume = two_days[:, cut:cut + 24].sum(axis=1)
            order = np.argsort(-volume, kind='stable')
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(symbols) + 1)
            j = contracts[part.index]
            assert (volume[j] > 0).all()
            rolling[part.index] = ranks[j]
    assert (rolling > 72).all()
    np.testing.assert_array_equal(rolling, rows.rolling_rank.to_numpy())
    print('Independent candidate ranks and labels', len(rows), int(before.sum()))
    return contracts, t + 1


def account(fills, calendar):
    hour = calendar['day'].astype(np.int64) * 24 + calendar['hour']
    instrument = calendar['asset']
    payment = calendar['rate'] * calendar['settle']
    shape = (len(calendar['days']), len(calendar['symbols']))
    marks = np.full(shape, np.nan)
    marks.flat[calendar['cells']] = calendar['mark']
    records = {}
    for symbol, trades in fills.groupby('id'):
        j = int(symbol)
        positions = np.flatnonzero(instrument == j)
        positions = positions[np.argsort(hour[positions])]
        times, rates = hour[positions], payment[positions]

        def carry(units, start, end):
            # Old inventory pays at an exit boundary. A new position only pays
            # after entry. Delisting closures take place before the next day.
            left, right = times.searchsorted([start, end], side='right')
            return -units * rates[left:right].sum()

        units = 0.
        assert trades.ts.is_monotonic_increasing
        for row in trades.itertuples():
            assert units == row.before
            if not units:
                assert row.change > 0
                entry = int(row.ts)
                opening = row.change * row.price_fill
                cash = fees = income = 0.
            else:
                income += carry(units, last, row.ts - (row.kind == 2))
            last = row.ts
            units = row.after
            cash -= row.change * row.price_fill
            fees += row.cost
            if not units:
                assert (j, entry) not in records
                records[j, entry] = opening, cash, fees, income, cash - fees + income
        if units:
            income += carry(units, last, 24 * len(marks) - 1)
            cash += units * marks[-1, j]
            assert (j, entry) not in records
            records[j, entry] = opening, cash, fees, income, cash - fees + income
    return records


def main():
    if not __debug__:
        raise SystemExit('Verification needs Python assertions.')
    rows = pd.read_csv(OUTPUT / 'alert_trace.csv.gz', keep_default_na=False, na_values=[''])
    engine = load_engine()
    ledger = engine.run('fast1_L', trace=True)
    fills = pd.DataFrame(ledger.trades, columns=X)
    del engine
    with np.load(INPUT / 'calendar.npz', allow_pickle=False) as data:
        ids, entry = inspect_ranks(rows, data)
        records = account(fills, data)
    total = sum(v[-1] for v in records.values())
    np.testing.assert_allclose(1000. + total, ledger.series('nav')[-1], rtol=0., atol=1.e-8)
    matched = np.array([(j, t) in records for j, t in zip(ids, entry)]) & rows.selected
    np.testing.assert_array_equal(matched.to_numpy(), rows.opened.to_numpy())
    opened = rows[matched]
    audit = np.array([records[ids[i], entry[i]] for i in opened.index])
    reported = opened[['start', 'gross', 'fee', 'fund', 'net']].to_numpy()
    np.testing.assert_allclose(audit, reported, rtol=0., atol=1.e-8)
    hits = opened.before_day.to_numpy()
    assert (len(records), len(opened), hits.sum()) == (9566, 5801, 143)
    print('All new longs, comparable opens, pre-heat hits', len(records), len(opened), hits.sum())
    print('Maximum absolute error (USDT)', np.abs(audit - reported).max())
    print('Net P&L (hits, others, total)', audit[hits, -1].sum(),
          audit[~hits, -1].sum(), audit[:, -1].sum())


if __name__ == '__main__':
    main()
