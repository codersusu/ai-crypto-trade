"""Rebuild 96 published 1,000 USDT accounts without downloading the market archive.

Optionally compare all 49 monthly restarts of one case with its core benchmark.
Begin with the ranked opportunity log, not recorded positions or profits.
The compact execution archive must not be used to try a new strategy.
"""
from argparse import ArgumentParser
from collections import deque
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import hashlib
import numpy as np
import pandas as pd

from reconstruct9 import tranche, portfolio
from oracle9 import reference

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results/round9'
EVIDENCE = ROOT / 'research/data9'
POOLS = ('core', 'matched', 'hot', 'replace')
KINDS = ('open', 'limit', 'veto', 'guard')
FUNDS = ('base', 'none', 'cap')
STARTS = {'whole': '2021-01-01', 'late': '2025-01-01'}
END = '2026-12-26'
DAYS = pd.date_range('2020-12-24', END)
NAMES = [a + '_' + b for a, b in product(POOLS, KINDS)]


def read(name):
    return pd.read_csv(RESULTS / name, keep_default_na=False, float_precision='round_trip')


def targets(data):
    log = read('admissions.csv.gz')
    names = pd.Index(data['symbol'])
    d = DAYS.get_indexer(pd.to_datetime(log.signal))
    j = names.get_indexer(log.symbol)
    k = log['rank'].to_numpy() - 1
    assert (j >= 0).all() and (d >= 6).all() and (d < len(DAYS) - 2).all()
    assert np.array_equal(d + 2, DAYS.get_indexer(pd.to_datetime(log.execution)))
    assert np.all(np.diff(72 * d + k) > 0) and k.min() == 0 and k.max() == 71
    ids = np.full((len(DAYS) - 2, 72), -1, dtype=int)
    flow = np.full(ids.shape, np.nan)
    flagged = np.zeros(ids.shape, bool)
    ids[:6], flow[:6], flagged[:6] = data['warm'], data['warm_flow'], data['warm_hot']
    ids[d, k], flow[d, k] = j, log.flow14
    flagged[d, k] = log.positive | log.negative
    vol = np.full_like(flow, np.nan)
    negative = np.zeros_like(flagged)
    vol[ids >= 0], negative[ids >= 0] = data['vol'], data['veto']
    cohorts = {key: deque(maxlen=7) for key in POOLS}
    plans = {n: (np.full((len(ids), 27), -1, int), np.zeros((len(ids), 27))) for n in NAMES}
    for t, row in enumerate(ids):
        ranked = row[row >= 0].tolist()
        assert len(ranked) == len(set(ranked)) and len(ranked) >= 36
        f = dict(zip(ranked, flow[t]))
        sigma = dict(zip(ranked, vol[t]))
        marks = set(row[flagged[t]])
        watch = set(row[negative[t]])
        core = ranked[:36]
        extra = [c for c in ranked[36:] if c in marks][:6]
        groups = dict(core=core, matched=ranked[:36 + len(extra)], hot=core + extra,
                      replace=ranked[:30] + sorted(ranked[30:], key=lambda c: c not in marks)[:6])
        for key, group in groups.items():
            cohorts[key].append(tranche(group, f, sigma))
            if t < 6:
                continue
            longs, shorts = portfolio(cohorts[key], group)
            for style in KINDS:
                shrink = style in ('guard', 'limit')
                veto = style in ('guard', 'veto')
                short = [c for c in shorts if not veto or c not in watch]
                ratio = len(short) / max(len(shorts), 1) if veto else 1.
                target = {c: (min(.10, 5 * w / 6) if shrink else w) * ratio for c, w in longs.items()}
                target.update({c: -.05 if shrink else -.06 for c in short})
                columns, weights = plans[key + '_' + style]
                columns[t, :len(target)] = list(target)
                weights[t, :len(target)] = list(target.values())
    return plans


class Sparse:
    """Fail on any missing market key. Never assume a delisting for an absent row."""
    def __init__(self, values, lookup):
        self.values, self.lookup = values, lookup

    def __getitem__(self, key):
        return self.values[key[:-2] + (self.lookup[key[-2:]],)]


def exchange(data):
    day, asset = data['day'].astype(int).tolist(), data['asset'].astype(int).tolist()
    lookup = {pair: i for i, pair in enumerate(zip(day, asset))}
    assert len(lookup) == len(day)
    daily = {}
    for i, values in enumerate(data['daily']):
        for t in range(7, len(DAYS)):
            daily[i, t] = {}
        for t, j, v in zip(day, asset, values):
            daily[i, t][j] = v
    market = SimpleNamespace(buf=daily, idx=DAYS, rules=data['rules'])
    tape = Sparse(data['windows'], lookup)
    normal = np.stack((data['flow_pay'], -data['flow_pay']))
    costs = {'base': normal, 'cap': normal + data['cap_delta'], 'none': np.zeros_like(normal)}
    return market, tape, {name: Sparse(rows, lookup) for name, rows in costs.items()}


def describe(date, case, plan, orders, symbols, start, path, market):
    t = DAYS.get_loc(date)
    ids, weights = plan
    pool, kind = case.split('_')
    signal = DAYS[t - 2].strftime('%Y-%m-%d')
    print(case, 'UTC 执行日', date, '选币信号日', signal)
    if kind in ('veto', 'guard'):
        print('撤空检查使用截至', DAYS[t - 1].date(), '已结算的资金费')
    log = read('admissions.csv.gz')
    current = log[log.signal == signal]
    core = current['rank'] <= 36
    chosen = core if pool == 'core' else current['in_' + pool]
    def members(selection):
        return '、'.join(f'{r.symbol} (#{r.rank})' for r in current[selection].itertuples()) or '无'
    print('相对前 36 名新增', members(chosen & ~core))
    print('相对前 36 名移出', members(core & ~chosen))
    print('合约，开盘目标权重，期初数量，交易后数量，日末按标记价计的权重')
    goal = {j: w for j, w in zip(ids[t - 2], weights[t - 2]) if abs(w) > 1e-10}
    lots = np.zeros(len(symbols), dtype='i8')
    step = market.rules[:, 1]
    def add_fills(trades):
        keys = trades[:, 2].astype(int)
        np.add.at(lots, keys, np.rint(trades[:, 3] / step[keys]).astype('i8'))
    add_fills(orders[orders[:, 0] < t])
    before = lots * step
    add_fills(orders[orders[:, 0] == t])
    after = lots * step
    end = path[t - DAYS.get_loc(start), 0]
    active = set(goal) | set(np.flatnonzero(before)) | set(np.flatnonzero(after))
    for j in sorted(active):
        final = after[j] * market.buf[1, t][j] / end if after[j] else 0.
        print(f'  {symbols[j]:>16}   {goal.get(j, 0.):+.6%}   {before[j]:+.9g}   {after[j]:+.9g}   {final:+.6%}')
    print('模拟成交，00 强制退出，01 减仓，02 加仓')
    for _, hour, j, quantity, price, fee in orders[orders[:, 0] == t]:
        print(f'  {hour:02.0f} {symbols[int(j)]:>16}  数量 {quantity:+.10g}  价格 {price:.10g}  成本 {fee:.6f}')
    nav, opening, settled, paid, penalty = path[t - DAYS.get_loc(start), :5]
    print(f'开盘权益 {opening:.6f}，全日资金费 {settled:+.6f}，成本 {paid:.6f}，退出损失 {penalty:.6f}，日末净值 {nav:.6f}')


def restart_metrics(case, fund, plans, market, tape, pay):
    """Cold-start at all 49 month boundaries; reuse market history, never account state."""
    core = 'core_' + case.split('_')[1]
    cases = list(dict.fromkeys([core, case]))
    calc = []
    for name in cases:
        for first in pd.date_range('2021-01-01', '2025-01-01', freq='MS'):
            end = first + pd.Timedelta(days=719)
            path, _ = reference(market, tape, pay[fund], plans[name], False, first, end, 1000)
            nav = np.r_[1000., path[:, 0]]
            assert len(nav) == 721 and np.all(nav > 0)
            calc.append(dict(start=first.date().isoformat(), end=end.date().isoformat(),
                             name=name, fund=fund, fills=int(path[:, 5].sum()),
                             cagr=(nav[-1] / 1000.) ** (365. / 720.) - 1.,
                             dd=(1. - nav / np.maximum.accumulate(nav)).max()))
    fresh = pd.DataFrame(calc)
    published = read('restarts.csv.gz')
    keys = ['name', 'fund', 'start', 'end']
    ref = published[published.monthly & (published.fund == fund) & published.name.isin(cases)]
    actual = fresh.merge(ref, on=keys, suffixes=['', '_ref'], validate='one_to_one')
    assert len(actual) == len(ref) == 49 * len(cases)
    for field in ('cagr', 'dd', 'fills'):
        np.testing.assert_allclose(actual[field], actual[field + '_ref'], rtol=0., atol=1e-8)
    for name in cases:
        daily = fresh[fresh.name == name]
        c = daily.cagr
        print(name, fund, f'年化中位数 {c.median():.2%}，最低 {c.min():.2%}，最高 {c.max():.2%}，'
              f'达 50% 有 {(c >= .5).sum()}/49 个起点，盈利 {(c > 0).sum()}/49。')
    if core != case:
        by_start = fresh.pivot(index='start', columns='name', values=['cagr', 'dd'])
        gap = by_start.cagr[case] - by_start.cagr[core]
        better = (gap > 0.) & (by_start.dd[case] < by_start.dd[core])
        print(case, '相对', core, f'年化更高 {(gap > 0.).sum()}/49，收益更高且回撤更小 {better.sum()}/49。')
    print('已核对', len(actual), '个 720 日独立启动账户的收益、回撤和成交笔数。相邻窗口重叠。')


def main():
    parser = ArgumentParser(description=__doc__)
    if not __debug__:
        parser.error('Please run Python without -O so all audit assertions are active.')
    parser.add_argument('--monthly', action='store_true',
                        help='Replay the case and same-size core at 49 starts. Defaults to replace_limit and base.')
    parser.add_argument('--case', choices=NAMES)
    parser.add_argument('--fund', choices=FUNDS)
    parser.add_argument('--period', choices=STARTS)
    parser.add_argument('--date', help='UTC execution date. Requires --case, --period and --fund.')
    args = parser.parse_args()
    if args.monthly and (args.period or args.date):
        parser.error('--monthly checks all 49 starts. Do not specify --period or --date.')
    if args.date and not (args.case and args.period and args.fund and
                          args.date in DAYS.strftime('%Y-%m-%d') and STARTS[args.period] <= args.date <= END):
        parser.error('Choose one case, period, fund, and a valid YYYY-MM-DD in that period.')
    for line in (EVIDENCE / 'public9.sha256').read_text().splitlines():
        digest, filename = line.split('  ')
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == digest, filename
    with np.load(EVIDENCE / 'public9.npz', allow_pickle=False) as data:
        plans = targets(data)
        market, tape, pay = exchange(data)
        symbols = data['symbol']
    # No daily account outcome has been read up to this point.
    if args.monthly:
        restart_metrics(args.case or 'replace_limit', args.fund or 'base', plans, market, tape, pay)
        return
    requested = [([value] if value else choices) for value, choices in
                 ((args.case, NAMES), (args.period, STARTS), (args.fund, FUNDS))]
    paths = {}
    for case, period, fund in product(*requested):
        start = STARTS[period]
        path, orders = reference(market, tape, pay[fund], plans[case], False, start, END, 1000)
        if args.date:
            describe(args.date, case, plans[case], orders, symbols, start, path, market)
        paths[case, period, fund] = path[:, 0]
    # Compare every daily value to the published result after the replay.
    baseline = read('nav.csv.gz').set_index(['name', 'period', 'fund', 'date']).nav.sort_index()
    worst = 0.
    for key, v in paths.items():
        ref = baseline.loc[key]
        dates = pd.date_range(STARTS[key[1]], END).strftime('%Y-%m-%d')
        assert np.array_equal(ref.index.to_numpy(), dates)
        error = abs(v - ref.to_numpy()).max()
        assert error < 1.e-6, (key, error)
        worst = max(worst, error)
        if len(paths) == 1 or (key[1] == 'whole' and key[2] == 'base'):
            nav = np.r_[1000., v]
            cagr = (v[-1] / 1000.) ** (365. / len(v)) - 1.
            dd = (1 - nav / np.maximum.accumulate(nav)).max()
            print(*key, f'final {v[-1]:.2f}, CAGR {cagr:.2%}, max DD {dd:.2%}')
    print('Matched', len(paths), 'paths,', sum(map(len, paths.values())), 'account-days. Max NAV error', worst)


if __name__ == '__main__':
    main()
