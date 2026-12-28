"""Remove contracts before the liquidity sort, not from already-realized profits."""
from collections import defaultdict
from contextlib import ExitStack
from flow8 import (np, pd, NAMES, MAIN, OUT, FOUR, METHODS, SCOPES, Book, Lab, Research, locked,
                   csv, write)
from execution8 import run
from portability8 import prepare_scenarios, snapshot
from accounts8 import ALL

FOCUS = ('clock_quiet_risk','day_all_old','volume_all_old','day_all_full','clock_all_old','core7')


def lists(m,p,bar):
    from ledger8 import audit
    from attribution8 import decompose
    requests = defaultdict(set)
    # Previously known names; still not prospective in the historical backtest.
    for name in ALL:
        for x in sorted(FOUR):
            requests[(x,)].add(('known','one',name))
    table = csv(OUT/'by_asset.csv.gz')
    table = table[(table.fund=='base')&(table.pool=='base')]
    for name in FOCUS:
        for period in ('whole','late','dev'):
            if period=='dev':
                v,y,j = run(m,p,name,period,tape=bar,mode='full')
                h = audit(m,p[name],1000,y,j,bar,'base',gate=name in NAMES)
                _, by_symbol, *_ = decompose(m,y,h,dict(name=name,period=period,pool='base',fund='base'))
            else:
                by_symbol = table[(table.name==name)&(table.period==period)]
            for key, column in [('net','log_net'),('price','log_price_after'),('fund','log_income')]:
                for n in ((1,4,10) if key=='net' and period!='dev' else (4,)):
                    chosen = tuple(sorted(by_symbol.nlargest(n,column).symbol))
                    assert len(chosen)==n
                    requests[chosen].add((period, key+str(n), name))
    return requests


def main():
    m = Book()
    lab = Lab(m)
    base, _, _, _ = locked(lab)
    rows = []
    with ExitStack() as stack:
        ready = prepare_scenarios(stack,m)
        requests = lists(ready['base'][0],base,ready['base'][1])
        print('distinct lists',len(requests),flush=True)
        for i,(omit, tasks) in enumerate(sorted(requests.items()),1):
            needed = {entry[2] for entry in tasks}
            settings = [k.split('_') for k in sorted(needed) if k!='core7']
            plans = {}
            if settings:
                methods = [f for f in METHODS if any(x[0]==f for x in settings)]
                scopes = [s for s in SCOPES if any(x[1]==s for x in settings)]
                plans,_ = lab.make(methods,scopes,exclude=omit,legacy=True)
            if 'core7' in needed:
                plans['core7'] = Research(m, members=set(m.fc.columns)-set(omit)).plans['core']
            for source,metric,name in sorted(tasks):
                ids,w = plans[name]
                assert not np.isin(ids[w!=0], [m.symbol.index('p.'+x) for x in omit]).any()
                for fund in ('base','cap','none'):
                    market,tape = ready[fund]
                    for period in MAIN:
                        if source=='dev' and period=='whole':
                            continue
                        v = run(market,plans,name,period,tape=tape,mode='array')
                        rows.append(dict(name=name,source=source,metric=metric,omit='|'.join(omit),
                                 count=len(omit),period=period,fund=fund,**snapshot(v)))
            if i%10==0:
                print('removed',i,len(rows),flush=True)
    t,j = np.nonzero(m.missing)
    write('exclusion_missing.csv',pd.DataFrame(dict(symbol=np.asarray(m.symbol)[j],date=m.idx[t])))
    write('leave_out.csv.gz',rows)


if __name__ == '__main__':
    main()
