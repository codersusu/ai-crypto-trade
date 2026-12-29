"""Post-replay attribution and a direct rolling-window audit. No new portfolio choices."""
from run11b import *
from base11 import CAP
from accounts11 import by_asset

def original(m,plans):
    # Rebuild the most conspicuous result without Signals, rolling covariances or future dates.
    name='residual_outside_B'
    ids,wt=plans[name]
    btc=np.flatnonzero(m.symbols=='BTC').item()
    history=np.zeros((7,m.n))
    peak=0.
    count=0
    for d in range(m.start-2-6,m.t-2):
        price=m.close[d-89:d+1]
        volume=m.quote[d-29:d+1]
        avg=np.median(volume,axis=0)
        live=(np.isfinite(price).all(0)&m.paid[d-6:d+1].all(0)&(avg>=5.e6)&(volume[-1]>=1.25e6))
        j=np.flatnonzero(live)
        j=j[np.argsort(-avg[j],kind='stable')[72:]]
        row=history[d%7]
        row.fill(0.)
        if len(j)>=10:
            assets=np.r_[j,btc]
            p=price[-46:,assets]
            r=p[1:]/p[:-1]-1.
            b=r[:,-1]-r[:,-1].mean()
            beta=(b[:,None]*(r[:,:-1]-r[:,:-1].mean(0))).sum(0)/(b@b)
            gain=p[-1]/p[-31]-1.
            score=gain[:-1]-beta*gain[-1]
            vol=r[-21:,:-1].std(axis=0,ddof=1)
            for sign,limit in [(1,.22),(-1,.14)]:
                chosen=np.argsort(-sign*score,kind='stable')[:2]
                size=1./np.maximum(.015,vol[chosen])
                row[j[chosen]]=sign*np.minimum(limit,.4*size/size.sum())
        if d<m.start-2:continue
        test=history.mean(0)
        ref=np.bincount(ids[d].clip(min=0),weights=wt[d],minlength=m.n)
        assert np.array_equal(test!=0,ref!=0),ymd(m.date[d])
        peak=max(peak,abs(test-ref).max())
        count+=1
    assert peak<1.e-9
    print('Direct lookback windows',count,'max weight difference',peak)


def main():
    m=Day()
    plans,_=generate(m)
    assert inventory(m,plans)==json.loads(FROZEN.read_text())
    original(m,plans)
    h=Hours(m)
    e=configure(m,h)
    ref=read(DEST/'nav.csv.gz').set_index(['name','period','day']).sort_index()
    names=['C','E','cash80',*[k for k in plans if '_outside_' in k or k in
            ('residual_front_B','residual_equal36_B','residual_small_B','residual_tail_B','legacy_tail_B')]]
    sides=[];risk=[];sources=[]
    for name in names:
        if name in plans:
            i,w=plans[name]
            e.core[name]=(np.ascontiguousarray(lag(i,2,-1),dtype='i'),
                          np.ascontiguousarray(lag(w,2,0.),dtype='d'))
        c=Case(name,core=name,weight=1.) if name!='cash80' else Case(name,core='C',weight=.8)
        for period in ['whole','late']:
            r=e.run(c,period,'base',attr=True)
            np.testing.assert_array_equal(r.series('nav'),ref.loc[(name,period),'nav'].to_numpy())
            d=r.daily(m)
            d['start']=d.nav.shift().fillna(CAP)
            assert np.allclose(d.nav-d.start,d.lp+d.sp+d.lf+d.sf-d.lc-d.sc)
            for year,x in d.groupby(d.date.dt.year):
                l=x.lp.sum()+x.lf.sum()-x.lc.sum()
                s=x.sp.sum()+x.sf.sum()-x.sc.sum()
                sides.append(dict(name=name,period=period,year=year,start=x.start.iloc[0],end=x.nav.iloc[-1],
                    long_net=l,short_net=s,long_rate=l/x.start.iloc[0],short_rate=s/x.start.iloc[0],
                    long_fund=x.lf.sum(),short_fund=x.sf.sum(),long_fee=x.lc.sum(),short_fee=x.sc.sum(),
                    done=x.done.sum(),requested=x.want.sum(),breach=x.breach.sum(),pair_days=x.pair.sum()))
            z=d.loc[d.minslack.idxmin()]
            j=int(z.tight_id)
            risk.append(dict(name=name,period=period,slack=z.minslack,
                      utc=m.datehour(int(z.tight)) if z.minslack<1. else None,
                      largest_short=m.symbols[j] if j>=0 and z.minslack<1. else '',breach=z.breach,breach10=z.breach10))
            if name in ('C','E','residual_front_B','residual_outside_B','mix_residual_outside_B','legacy_outside_B'):
                sources.append(by_asset(m,r).assign(name=name,period=period))
    put('sides.csv.gz',sides,DEST)
    put('margin.csv',risk,DEST)
    put('attribution.csv.gz',pd.concat(sources,ignore_index=True),DEST)
    print('Checked',len(names),'books, both periods')


if __name__=='__main__':main()
