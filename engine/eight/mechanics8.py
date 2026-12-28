"""Mechanism checks for the locked signals. None of the controls enters the screen."""
import copy
from itertools import product
from flow8 import (np, NAMES, LEGACY, MAIN, CAPS, SPANS, METHODS, SCOPES, Book, Lab, FOUR, locked,
                   write)
from execution8 import run,sessions,scenario
from ledger8 import compare
from portability8 import snapshot
from factors import col


def overlap(m, lab, plans, alt, pool):
    """Compare ex-ante budgets, free of capital and rounding path dependence."""
    days, estimates = [], []
    def dense(target):
        ids, w = target
        a = np.zeros(m.fc.shape)
        i,j = np.nonzero(w)
        a[i, ids[i,j]-m.s] = w[i,j]
        compare(abs(a).sum(1),abs(w).sum(1),'net plan')
        return a
    # In a 14-day window the volume-weighted reading equals the daily mean
    # plus population covariance of signed flow with turnover, divided by mean turnover.
    signed = 2.*m.taker/m.fq - 1.
    mean_quote = m.fq.rolling(14).mean()
    covariance = (m.fq*signed).rolling(14).mean() - mean_quote*signed.rolling(14).mean()
    reconstructed = lab.data['day'] + covariance/mean_quote
    ratio = m.fq.rolling(14).max().to_numpy() / (14.*mean_quote.to_numpy())
    for scope in SCOPES:
        ids = alt['day_'+scope].ids
        valid = np.isfinite(alt['day_'+scope].raw) & np.isfinite(alt['volume_'+scope].raw)
        left = col(reconstructed.to_numpy(), ids)
        right = alt['volume_'+scope].raw
        err = compare(left[valid], right[valid], 'turnover covariance', 1.e-8)
        for period in MAIN:
            a,b = [m.idx.get_loc(t)-2 for t in SPANS[period]]
            mask = valid & ((np.arange(m.t)>=a)&(np.arange(m.t)<=b))[:,None]
            most = col(ratio,ids)[mask]
            daily = alt['day_'+scope].raw[mask]
            amount = right[mask]
            estimates.append(dict(pool=pool,scope=scope,period=period,n=int(mask.sum()),reconstruction_error=err,
                     peak_day_median=np.median(most),peak_day_p95=np.quantile(most,.95),
                     pct_dominant=(most>=.5).mean(),sign_disagreement=(daily*amount<0).mean(),
                     avg_difference=np.mean(np.abs(daily-amount))))
        for version in ('old','full'):
            values = {k:dense(plans[f'{k}_{scope}_{version}']) for k in METHODS}
            for first,second in [('volume','day'),('volume','clock'),('day','clock')]:
                x = values[first]
                y = values[second]
                for period in MAIN:
                    a,b = [m.idx.get_loc(t)-2 for t in SPANS[period]]
                    for side,sgn in [('long',1.),('short',-1.)]:
                        l = np.maximum(0.,x[a:b+1]*sgn)
                        r = np.maximum(0.,y[a:b+1]*sgn)
                        valid_days = (l.sum(1)>0.)&(r.sum(1)>0.)
                        share = np.minimum(l,r).sum(1)[valid_days] / np.maximum(l.sum(1),r.sum(1))[valid_days]
                        days.append(dict(pool=pool,period=period,scope=scope,version=version,first=first,
                                      second=second,side=side,n=len(share),overlap=share.mean(),
                                      changed=(share<1.-1.e-8).mean(),median=np.median(share)))
    return days, estimates


def thresholds(m, plans):
    records = []
    for period, name in product(MAIN,NAMES):
        a,b = [m.idx.get_loc(v) for v in SPANS[period]]
        ids,w = plans[name]
        use = np.arange(a,b+1)
        use = use[ids[use-2,0]>=0]
        targets = ids[use-2]
        weights = abs(w[use-2])
        step_value = m.buf[0,use[:,None],targets]*m.rules[targets,1]
        minimum = np.maximum(m.rules[targets,0],5.)
        # Minimum capital for a flat target. Capacity, impact and partial execution
        # can still prevent a fill. A missing open is infeasible at every size.
        with np.errstate(divide='ignore',invalid='ignore'):
            min_lots = np.ceil((minimum-1.e-8)/step_value)
            need = np.where(step_value>0.,(min_lots-1.e-8)*step_value/weights,np.inf)
        both = np.maximum(need[:,:6].min(1),need[:,6:].min(1))
        all_names = need.max(1)
        for cap in CAPS:
            records.append(dict(name=name,period=period,cap=cap,active=len(use),
                       any_pair=int((both<=cap).sum()),all_twelve=int((all_names<=cap).sum()),
                       slots=int((need<=cap).sum()),missing=int((~np.isfinite(need)).sum()),
                       min_pair=np.min(both),median_pair=np.median(both),p95_pair=np.quantile(both,.95),
                       median_full=np.median(all_names),p95_full=np.quantile(all_names,.95)))
    write('minimums.csv', records)


def controls(m, lab, plans, drop, tape):
    reverse = copy.copy(lab)
    reverse.data = {k:-v for k,v in lab.data.items()}
    clean = Lab(m,clean=True)
    records = []
    for pool,original in [('base',plans),('exclude4',drop)]:
        options = dict(legacy=True, exclude=() if pool=='base' else FOUR)
        opposite,_ = reverse.make(**options)
        filtered,_ = clean.make(**options)
        complete,_ = lab.make(methods=['clock'],complete=True,**options)
        for name in NAMES:
            if name.endswith('_full'):
                # With no boundary ties, reversing the input also exchanges
                # the sides of the symmetric portfolio. Other versions keep
                # the original risk scale in controls.csv.gz.
                i,w = original[name]
                j,v = opposite[name]
                assert np.array_equal(i[:,:6],j[:,6:]) and np.array_equal(i[:,6:],j[:,:6])
        for fund in ('base','cap','none'):
            with scenario(m,tape,fund):
                for name,window in product(LEGACY[:-1],MAIN):
                    tests = dict(forward=original,reverse=opposite,no_disputed=filtered)
                    if name in complete:
                        tests['no_fallback'] = complete
                    for test,p in tests.items():
                        v = run(m,p,name,window,tape=tape,mode='array')
                        records.append(dict(name=name,period=window,fund=fund,pool=pool,
                                    test=test,**snapshot(v)))
            print('legacy controls',pool,fund,flush=True)
    write('legacy_controls.csv',records)


def main():
    m = Book()
    lab = Lab(m)
    base,drop,grid,alt = locked(lab)
    thresholds(m,base)
    a,b = overlap(m,lab,base,grid,'base')
    c,d = overlap(m,lab,drop,alt,'exclude4')
    write('overlap.csv',a+c)
    write('turnover_dependence.csv',b+d)
    controls(m,lab,base,drop,sessions(m))


if __name__ == '__main__':
    main()
