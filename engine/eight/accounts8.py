"""Observed accounts and same-order-rule counterfactuals. No retrospective top-ups."""
from itertools import product
from flow8 import pd, NAMES, LEGACY, MAIN, PERIODS, CAPS, SPOTCHECK, Book, Lab, locked, write
from execution8 import sessions, scenario, run, replay

ALL = NAMES + LEGACY
# Extra diagnostics for previously locked portfolios. These cannot win the main comparison.
FOLLOW = SPOTCHECK + ('day_all_old','clock_all_old','day_all_full','day_quiet_old')
JOINT = dict(lag=3, mult=2.)
STRESS = dict(ordinary={}, joint=JOINT, delay=dict(lag=3), double=dict(mult=2.),
              thin=dict(participation=.00001, part=.00002), no_gate=dict(gate=False),
              min10=dict(minorder=10.), heavy_exit=dict(penalty=1.))
FUNDS = ('base', 'cap', 'none', 'half', 'debit', 'direct', 'stress', 'minus4')
CONFIGS = (('base','base'), ('exclude4','cap'), ('base','none'),
           ('exclude4','none'), ('exclude4','base'), ('base','cap'))


def simulate_grid(m, p, drop, tape):
    curves, stats, daily = [], [], []
    for fund in FUNDS:
        for path, tt in [('daily', None), ('hourly', tape)]:
            if tt is None and fund != 'base':
                continue
            with scenario(m, tt, fund):
                for pool, plans in [('base', p), ('exclude4', drop)]:
                    if fund == 'minus4' and pool != 'base':
                        continue
                    tests = ['ordinary']
                    if tt is not None and fund in ('base', 'cap','none'):
                        tests.append('joint')
                    if tt is not None and ((pool, fund) in CONFIGS[:2]):
                        tests += ['double','delay','thin','min10','heavy_exit','no_gate']
                    for test in tests:
                        periods = PERIODS if test=='ordinary' and fund in ('base','cap','none') else MAIN
                        caps = CAPS if fund in ('base','cap','none') else (1000,)
                        names = NAMES if test == 'no_gate' else ALL
                        for name, cap, window in product(names, caps, periods):
                            info = dict(name=name, cap=cap, period=window, path=path,
                                        pool=pool, fund=fund, test=test)
                            summary, df = run(m, plans, name, window, cap, mode='days',
                                              tape=tt, **STRESS[test])
                            assert not (set(summary) & set(info))
                            stats.append({**info, **summary})
                            if tt is None or window not in MAIN or test != 'ordinary':
                                continue
                            if (pool, fund) in CONFIGS and cap==1000 and name in ALL and window=='whole':
                                curves.append(df[['nav']].reset_index().assign(**info))
                            if (pool, fund) in CONFIGS[:4] and cap==1000 and name in FOLLOW:
                                daily.append(df.reset_index().assign(**info))
            print('executed', path, fund, len(stats), flush=True)
    write('accounts.csv.gz', stats)
    write('paths.csv.gz', pd.concat(daily, ignore_index=True))
    write('nav.csv.gz', pd.concat(curves, ignore_index=True))


def mechanisms(m, lab, p, drop, tape):
    rows = []
    for pool, plans in [('base',p), ('exclude4',drop)]:
        options = dict(exclude=() if pool=='base' else ('BTW','SIREN','EVAA','LAB'))
        complete, _ = lab.make(methods=['clock'], complete=True, **options)
        clean, _ = Lab(m, clean=True).make(**options)
        for fund in ['base','none','cap']:
            with scenario(m, tape, fund):
                for name, per in product(NAMES, MAIN):
                    ids, w = plans[name]
                    tests = {'forward':(ids,w), 'reverse':(ids,-w), 'no_disputed':clean[name]}
                    if name in complete:
                        tests['no_fallback'] = complete[name]
                    for test, targets in tests.items():
                        value = replay(m, targets, per, tape=tape)
                        rows.append(dict(name=name, cap=1000, pool=pool, fund=fund, period=per,
                                         test=test, **value))
        print('controls', pool, len(rows), flush=True)
    write('controls.csv.gz', rows)


def main():
    m = Book()
    lab = Lab(m)
    p, drop, _, _ = locked(lab)
    tape = sessions(m)
    simulate_grid(m, p, drop, tape)
    mechanisms(m, lab, p, drop, tape)


if __name__ == '__main__':
    main()
