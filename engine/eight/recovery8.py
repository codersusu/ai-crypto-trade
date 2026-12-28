"""Reproduce the preliminary gaps and quantify the impact of extending only the fill tape."""
from flow8 import OUT, Book, Lab, csv, locked, write
from execution8 import sessions, scenario, run
from accounts8 import STRESS
from hourly import gaps


def main():
    m = Book()
    base, drop, _, _ = locked(Lab(m))
    old = sessions(m, supplement=False)
    data = csv(OUT/'accounts.csv.gz').query("path=='hourly'")
    recovered, missing, tested = [], set(), 0
    for fund, subset in data.groupby('fund',sort=False):
        with scenario(m, old, fund):
            for x in subset.itertuples():
                tested += 1
                plans = base if x.pool=='base' else drop
                opts = STRESS[x.test]
                v = run(m,plans,x.name,x.period,x.cap,tape=old,mode='array',**opts)
                if v[:,23].sum()==0.:
                    assert abs(v[-1,0]-x.final)<1.e-7
                    continue
                stats,y,j = run(m,plans,x.name,x.period,x.cap,tape=old,mode='full',**opts)
                absent = gaps(m, plans[x.name], y, j, old, opts.get('lag',2))
                missing.update(absent)
                recovered.append(dict(name=x.name,period=x.period,pool=x.pool,fund=x.fund,cap=x.cap,test=x.test,
                                 before_miss=stats['miss'],after_miss=x.miss,before=stats['cagr'],after=x.cagr,
                                 difference=x.cagr-stats['cagr'],before_orders=stats['trades'],after_orders=x.trades))
        print(fund,tested,len(recovered),flush=True)
    write('initial_gaps.csv',[dict(code=t*m.n+j,symbol=m.symbol[j],date=m.idx[t]) for t,j in sorted(missing)])
    write('recovered_orders.csv',recovered)


if __name__ == '__main__':
    main()
