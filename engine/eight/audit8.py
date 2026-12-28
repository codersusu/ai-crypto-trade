"""Replay primary & comparator accounts. Reconcile all fills, hours and risk bounds."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

from flow8 import np, pd, NAMES, OUT, Book, Lab, csv, locked, write
from execution8 import sessions, scenario, kernel, run
from ledger8 import audit, prepare, compare
from margin8 import frozen, margin
from keys8 import checks
from accounts8 import STRESS, FOLLOW


def one(case):
    pool, fund, name, cap, window, test = case
    p = plans[pool]
    opts = STRESS[test].copy()
    opts.setdefault('gate', name in NAMES)
    stats, days, j = run(m, p, name, window, cap, tape=tape, mode='full', **opts)
    result = dict(pool=pool, fund=fund, name=name, cap=cap, period=window, test=test,
                  **{k:stats[k] for k in ('cagr','dd','final','trades','forced','miss','ruin','cost','net_funding')})
    capture = (name in FOLLOW and test=='ordinary' and cap==1000 and window=='whole')
    if stats['ruin']:
        return {**result, 'status':'ruin'}, None
    if not len(j):
        assert np.all(days.nav==cap)
        return {**result, 'status':'idle'}, None
    h = audit(m, p[name], cap, days, j, tape, fund, **opts)
    result.update(h.info)
    risk, path = margin(m, h, cap, days, bounds, capture=capture)
    result.update(risk)
    if capture:
        path = path.assign(name=name,pool=pool,fund=fund)
    if capture and fund=='base':
        # The old independent auditor has no asymmetric-settlement code. Verify
        # exact equivalence in the domain where both can be applied.
        from hourly import margin as former
        from ledger import reconcile
        from audit_margin import select_bounds
        prior = former(m,cap,days,j,select_bounds(m,days,j,bounds))
        for k in ('active_hours','breach_hours','partial_breach','min_partial','jump_limit',
                  'shock500','shock_days500','shock_days1131','shock_pair_days','shock_all_days','breach10'):
            compare(risk[k],prior[k],k)
        info, coins, events, pnl = reconcile(m,p[name],window,cap,days,j,hourly=True,tape=tape)
        compare(info['price_sum'],h.value.sum(),'independent price decomposition')
        result['prior_checked'] = 1
    return {**result, 'status':'hourly' if not risk['uncovered'] else 'daily_bound'}, path


def main():
    global m, plans, tape, bounds
    m = Book()
    base, drop, _, _ = locked(Lab(m))
    plans = dict(base=base, exclude4=drop)
    tape = sessions(m)
    prepare(m)
    bounds = frozen(m)
    kernel()
    rows, curves = [], []
    for fee in ('base','cap','none'):
        cases = [v for v in checks() if v[1]==fee]
        with scenario(m,tape,fee):
            with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as workers:
                for record, trace in workers.map(one,cases,chunksize=3):
                    rows.append(record)
                    if trace is not None:
                        curves.append(trace)
                    if len(rows)%100==0:
                        print('hour audits', len(rows), flush=True)
    data = pd.DataFrame(rows)
    actual = csv(OUT/'accounts.csv.gz').query("path=='hourly'")
    merged = data.merge(actual,on=['pool','fund','name','cap','period','test'],
                        validate='one_to_one',suffixes=['','_account'])
    assert len(merged)==len(data)==len(set(checks()))
    for k in ('cagr','dd','final','trades','forced','miss','ruin','cost','net_funding'):
        compare(merged[k],merged[k+'_account'],k)
    write('hour_audit.csv.gz', data)
    write('margin_paths.csv.gz', pd.concat(curves,ignore_index=True))
    print(data.status.value_counts().to_dict(),flush=True)


if __name__ == '__main__':
    main()
