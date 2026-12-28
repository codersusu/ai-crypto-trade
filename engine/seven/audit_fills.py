"""Optional order-level checks across the published round-seven simulation grid.

Run after reproduce7.sh. This only replays locked paths and prints counts.
Special exits on unavailable markets are included in the inventory checks.
They have no executable price and are excluded from ordinary trade counts.
"""
from collections import Counter
import numpy as np
import pandas as pd

from hourly import execution, hourly_data
from ledger import check_orders
from suite import OUT7, csv, setup, simulate


def inspect_order_stream(market, stream, options, tape):
    if stream.empty:
        return 0
    assert stream.time.is_monotonic_increasing
    assert stream.kind.isin([1, 2, 3]).all()
    # Inventory from a second summation, including forced exits. The simulator
    # clips numerically tiny residuals to zero in units of the exchange step.
    step = market.rules[stream.id, 1]
    inventory = stream.groupby('id', sort=False).units.cumsum().to_numpy()
    assert np.all(np.abs(inventory - stream.position.to_numpy()) <= .0002 * step)
    assert np.all((stream.id >= market.s) | (inventory >= -.0002 * step))
    forced = stream.kind == 2
    assert (stream.loc[forced, 'position'] == 0).all()
    regular = stream[~forced]
    if regular.empty:
        return 0

    stamp = regular.time - regular.signal
    assert (stamp == pd.Timedelta(days=options.get('lag', 2))).all()
    assert not regular.duplicated(['time', 'id', 'session']).any()
    phase = regular.session.to_numpy()
    assert np.isin(phase, [1, 2]).all()
    delta = regular.units.to_numpy()
    after = regular.position.to_numpy()
    before = after - delta
    lot = market.rules[regular.id, 1]
    negligible = lot * .0002
    assert np.all(np.abs(delta / lot - np.rint(delta / lot)) < .001)
    assert np.all((np.abs(before) <= negligible) | (np.abs(after) <= negligible)
                  | (np.sign(before) == np.sign(after)))
    assert np.all((np.abs(after) > np.abs(before)) == (phase == 2))

    minimum = np.maximum(market.rules[regular.id, 0], options.get('minorder', 5.))
    value = np.abs(regular.price.to_numpy() * delta)
    reduce_only = (phase == 1) & (regular.id.to_numpy() >= market.s)
    assert np.all((value + 1.e-7 >= minimum) | reduce_only)
    detail = check_orders(market, stream, tape=tape, mult=options.get('mult', 1.))
    assert detail['outside_trade_bar'] == 0
    if tape is not None:
        assert detail['max_hour_ratio'] <= options.get('participation', .0001) + 1.e-10
    return len(regular)


def audit_group(market, plans, records, name, options, expected, tape=None):
    assert len(records) == expected
    assert not records.duplicated(['name', 'period', 'cap']).any()
    counts = Counter()
    for row in records.itertuples():
        try:
            stats, _, orders = simulate(market, plans[row.name], row.period, row.cap,
                                         mode='full', tape=tape, **options)
            np.testing.assert_allclose(stats['final'], row.final, atol=2.e-8, rtol=1.e-10)
            trades = inspect_order_stream(market, orders, options, tape)
            assert trades == stats['trades'] == row.trades
        except AssertionError as error:
            raise AssertionError((name, row.name, row.cap, row.period)) from error
        counts.update(paths=1, trades=trades, special_exits=len(orders)-trades)
    print(name, dict(counts), flush=True)
    return counts


def main():
    market, _, _, plans = setup()
    daily = csv(OUT7 / 'strategies.csv')
    totals = audit_group(market, plans, daily, 'daily', {}, 33*3*8)
    stress = csv(OUT7 / 'stress.csv.gz')
    for test, options in [('guard', {'guard': True}), ('joint', {'lag': 3, 'mult': 2.}),
                          ('min10', {'minorder': 10.})]:
        rows = stress[stress.scenario == test]
        totals.update(audit_group(market, plans, rows, test, options, 33*3*3))
    hourly = csv(OUT7 / 'hour_scenarios.csv')
    assert len(hourly) == 225 and set(hourly.test) == {'base', 'joint', 'thin'}
    tape = hourly_data(market)
    with execution(market, tape):
        for test, options in [('base', {}), ('joint', {'lag': 3, 'mult': 2.}),
                              ('thin', {'participation': .00001})]:
            rows = hourly[hourly.test == test]
            totals.update(audit_group(market, plans, rows, 'hour_' + test, options,
                                      {'base': 108, 'joint': 69, 'thin': 48}[test], tape=tape))
    print('All audited paths', dict(totals))


if __name__ == '__main__':
    main()
