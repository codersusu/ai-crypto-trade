"""Paired daily execution only. The signal always comes from Binance aggressor volume."""
from itertools import product
import copy
from flow8 import np, Book, Lab, FOUR, CAPS, SPANS, write
from execution8 import run, scenario
from portability8 import NOMINEES
from accounts8 import JOINT
from pools import transfer


def main():
    b = Book()
    x = Book(venue='bybit')
    main = Lab(b)
    _, grid = main.make()
    fixed = {name:q.fixed for name,q in grid.items()}
    secondary = Lab(x,source=main)
    # First compare identical targets on the two venues. Require same-date
    # prices, liquidity and contract sizes on each, before ranking on Binance.
    shared = copy.copy(main)
    other = x.fc.reindex_like(b.fc)
    same = (b.fc/other-1.).abs()<=.10
    shared.join = same & secondary.liquidity.reindex_like(b.fc).notna() & secondary.allowed.reindex_like(b.fc).eq(True)
    rows, counts = [], []
    for kind, lab in [('shared',shared),('local',secondary)]:
        for case in ('base','exclude4'):
            q, grid = lab.make(legacy=True, fixed=fixed, exclude=() if case=='base' else FOUR)
            for k, feature in grid.items():
                lo, hi = [lab.m.idx.get_loc(v)-2 for v in SPANS['late']]
                count = np.isfinite(feature.score[lo:hi+1]).sum(1)
                counts.append(dict(selection=kind, pool=case, signal=k, dates=len(count), minimum=count.min(),
                         n_median=np.median(count), active=feature.active[lo:hi+1].sum(),
                         flat=feature.fixed, tickers=lab.m.fc.shape[1]))
            for venue in ([b,x] if kind=='shared' else [x]):
                plans = q if lab.m is venue else {name:transfer(target,b,x) for name,target in q.items()}
                for fee in ('base','cap','none','debit','half','direct'):
                    with scenario(venue,None,fee):
                        for name, cap in product(NOMINEES,CAPS if fee=='base' else (1000,)):
                            for test, kwargs in ([('ordinary',{}),('joint',JOINT)] if fee in ('base','cap')
                                                 else [('ordinary',{})]):
                                stats = run(venue, plans, name, 'late', cap, **kwargs)
                                rows.append(dict(selection=kind,pool=case,venue=venue.src,name=name,cap=cap,
                                         fund=fee,test=test,**stats))
                print('venue',kind,case,venue.src,len(rows),flush=True)
    write('venues.csv.gz',rows)
    write('venue_coverage.csv',counts)


if __name__ == '__main__':
    main()
