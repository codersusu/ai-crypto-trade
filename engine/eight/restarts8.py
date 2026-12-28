"""Independent flat starts with warm market history. All hold 720 calendar days."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from flow8 import np, pd, CUTOFF, CAPS, Book, Lab, locked, write
from execution8 import sessions, scenario, run, kernel
from accounts8 import ALL


def starts(m, freq):
    dates = pd.date_range('2021-01-01', '2025-01-01', freq='MS') if freq == 'monthly' else (
            pd.date_range('2021-01-01', pd.Timestamp(CUTOFF)-pd.Timedelta(days=719)))
    assert len(dates) == (49 if freq=='monthly' else 1467)
    return m.idx.get_indexer(dates)


def stats(v, cap):
    nav = v[:, 0]
    peak = np.maximum.accumulate(np.r_[cap, nav])[1:]
    hit = lambda x, k: int(((x > 0) & (v[:, 19] <= 1.05*k*x)).sum())
    return (float((nav[-1]/cap)**(365./len(nav))-1.), float((1.-nav/peak).max()),
            int(v[:, 11].sum()), hit(v[:, 17], 5), hit(v[:, 18], 5), hit(v[:, 3], 2),
            int(v[:, 23].sum()), int(v[:, 25].sum()), int(((v[:, 2]>0)&(v[:, 3]>0)).sum()),
            int(v[:, 6].sum()))


COLUMNS = 'cagr dd ruin hit500 hit2x500 hitall200 miss blocked both fills'.split()


def task(spec):
    name, cap, which = spec
    plans = portfolios[which]
    freq = 'daily' if cap == 1000 else 'monthly'
    offsets = starts(market, freq)
    data = [stats(run(market, plans, name, (i,i+719), cap, mode='array', tape=tape), cap)
            for i in offsets]
    return pd.DataFrame(data, columns=COLUMNS).assign(name=name, cap=cap, pool=which,
           start=market.idx[offsets], end=market.idx[offsets+719], monthly=market.idx[offsets].is_month_start &
           (market.idx[offsets]<='2025-01-01'))


def summarize(frame, freq):
    def share(x):
        return np.mean(x >= .5)
    tab = frame.groupby(['pool','fund','name','cap'], sort=True).agg(
        n=('cagr','size'), low=('cagr','min'), p05=('cagr',lambda v:v.quantile(.05)),
        p25=('cagr',lambda v:v.quantile(.25)), median=('cagr','median'),
        p75=('cagr',lambda v:v.quantile(.75)), p95=('cagr',lambda v:v.quantile(.95)),
        best=('cagr','max'), positive=('cagr',lambda v:(v>0).mean()), reached=('cagr',share),
        maxdd=('dd','max'), meddd=('dd','median'), ruined=('ruin','sum'), hit=('hit500','max'),
        pair=('hit2x500','max'), allshort=('hitall200','max'), missing=('miss','max'),
        active=('both','median'), idle=('fills',lambda v:(v==0).sum()))
    assert tab.n.eq(49 if freq=='monthly' else 1467).all()
    return tab.reset_index().assign(freq=freq)


def main():
    global market, portfolios, tape
    market = Book()
    p, drop, _, _ = locked(Lab(market))
    portfolios = {'base':p, 'exclude4':drop}
    tape = sessions(market)
    kernel()
    out = []
    for fee in ('base','cap','none'):
        with scenario(market, tape, fee):
            tasks = product(ALL, CAPS, portfolios)
            with ProcessPoolExecutor(2, mp_context=mp.get_context('fork')) as workers:
                for i, frame in enumerate(workers.map(task, tasks), 1):
                    out.append(frame.assign(fund=fee))
                    if i%30 == 0:
                        print('cohorts',fee,i,flush=True)
    d = pd.concat(out, ignore_index=True)
    monthly = d[d.monthly].copy()
    daily = d[d.cap==1000].copy()
    write('restarts.csv.gz', d)
    write('start_summary.csv', pd.concat([summarize(monthly,'monthly'), summarize(daily,'daily')]))


if __name__ == '__main__':
    main()
