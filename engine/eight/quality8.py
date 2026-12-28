"""Audit sensitivity only. Change ambiguous data for the already chosen contracts and dates.

There is no selection of a preferred feed on the basis of account returns.
"""
from itertools import product
from flow8 import (np,pd,ROOT,OUT,MAIN,SPANS,Book,Lab,FOUR,Research,locked,write,csv,
                   hourly_imbalance)
from execution8 import run,sessions,scenario
from compare8 import SOURCES
from ledger8 import compare

FOLDER = ROOT/'research/data8'


def match(m,tape):
    raw = csv(FOLDER/'print_checks.csv',parse_dates=['date'])
    prior = csv(OUT/'tape_review.csv.gz',parse_dates=['date'])
    bad = prior[prior.filter(regex='gap').gt(.0001).any(axis=1)]
    z = bad.merge(raw,on=['symbol','date'],suffixes=['_minute',''],validate='one_to_one')
    assert len(z)==len(bad)==len(raw)
    d = m.idx.get_indexer(z.date)
    col = m.fc.columns.get_indexer(z.symbol)
    a = col+m.s
    assert (d>=0).all() and (col>=0).all()
    for k in ('o','h','l','c'):
        compare(z[k],z[k+'_minute'],'raw/minute price')
    summary = z[['symbol','date','raw','trades','holes','reversals']].copy()
    for k,mapper in [('quote','day_quote'),('taker','day_buy')]:
        summary[k+'_day'] = abs(z[k]/z[mapper]-1.)
        summary[k+'_minute'] = abs(z[k]/z[k+'_minute']-1.)
    for hr in (1,2):
        cap = np.minimum(z['v'+str(hr-1)],z['v'+str(hr)])
        summary['cap'+str(hr)+'_hour'] = abs(cap/tape[hr*2-1,d,a]-1.)
        summary['price'+str(hr)+'_hour'] = abs(z['px'+str(hr)]/tape[hr*2-2,d,a]-1.)
    write('print_review.csv',summary)
    return z, d, col


def main():
    m = Book()
    before = Lab(m)
    base,ex4,p,q = locked(before)
    tape = sessions(m)
    z, t, j = match(m,tape)
    daily_hour = hourly_imbalance(m)[0]
    rows = []
    expected = csv(OUT/'decision.csv').query('cap==1000').set_index(['mode','name'])
    for source,suffix in [('minute','_minute'),('raw_fill','')]:
        # Use the same alternative for all of turnover, taker flow, hourly
        # imbalance, dynamic liquidity, both execution hours and the lagged cap.
        m.fq = m.fq.copy()
        m.taker = m.taker.copy()
        for d,c,v in zip(t,j,z.to_dict('records')):
            m.fq.iat[d,c] = v['quote'+suffix]
            m.taker.iat[d,c] = v['taker'+suffix]
            daily_hour.iat[d,c] = v['avg'+suffix]
            for hr in (1,2):
                tape[2*hr-2,d,c+m.s] = v['px'+str(hr)+suffix]
                tape[2*hr-1,d,c+m.s] = min(v['v'+str(hr-1)+suffix],v['v'+str(hr)+suffix])
        m.buf[2,:,m.s:] = m.fq.rolling(30,min_periods=15).median().clip(upper=m.fq,axis=None).shift().fillna(0.)
        new = Lab(m)
        new.data['clock'] = daily_hour.fillna((2.*m.taker-m.fq)/m.fq).rolling(14).mean()
        for pool,original,grid in [('base',base,p),('exclude4',ex4,q)]:
            # Preserve the frozen mean scale. This is a feed test, not a recalibration.
            plans,_ = new.make(legacy=True,exclude=() if pool=='base' else FOUR,
                               fixed={k:v.fixed for k,v in grid.items()})
            plans['core7'] = Research(m,pool=pool).plans['core']
            changes = {}
            for name,(ids,w) in plans.items():
                a,b = original[name]
                def dense(i,v):
                    x = np.zeros(m.fc.shape)
                    l,r = np.nonzero(v)
                    x[l,i[l,r]-m.s] = v[l,r]
                    return x
                changes[name] = (abs(dense(ids,w)-dense(a,b))>1.e-10).any(axis=1)
            for pick,fund,mode in SOURCES:
                if pool!=pick:
                    continue
                with scenario(m,tape,fund):
                    for name,period in product(plans,MAIN):
                        s = run(m,plans,name,period,tape=tape)
                        l,r = [m.idx.get_loc(v)-2 for v in SPANS[period]]
                        old = expected.loc[(mode,name),period+'_cagr']
                        rows.append(dict(source=source,name=name,mode=mode,period=period,
                                         target_days=changes[name][l:r+1].sum(),base=old,cagr=s['cagr'],
                                         difference=s['cagr']-old,dd=s['dd'],missing=s['miss']))
        print('Replayed',source,len(rows),flush=True)
    write('feed_sensitivity.csv',rows)


if __name__ == '__main__':
    main()
