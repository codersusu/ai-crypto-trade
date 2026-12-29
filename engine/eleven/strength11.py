"""Descriptive signal gradient and like-for-like checks. These bins cannot send orders."""
from diagnostics11 import *
def main():
    m=Day();s=Signals(m);h=Hours(m)
    a=read(OUT/'pulse_events.csv.gz')
    data=pulse_context(m,h,a)
    subset=data[data.peer.notna()].copy()
    check=pd.DataFrame(dict(hour=subset.hour.to_numpy(),symbol=subset.peer.to_numpy(),
                        sign=subset.sign.to_numpy()))
    idx=pd.Index(m.symbols).get_indexer(check.symbol)
    assert (idx>=0).all()
    check['cold']=s.cold[check.hour.to_numpy()//24-1,idx]
    comp=pulse_context(m,h,check)
    for k in ['cold','clean','rolling','move1','move24']:subset['peer_'+k]=comp[k].to_numpy()
    pairs=[];grades=[];stats=[];years=[]
    for period in ['whole','late']:
        lo,hi=m.span(period)
        for side in ['L','S']:
            tag=dict(period=period,side=side)
            x=data[(data.hour>=lo*24)&(data.hour<(hi+1)*24)&(data.sign==side)].copy()
            y=subset[(subset.hour>=lo*24)&(subset.hour<(hi+1)*24)&(subset.sign==side)].copy()
            for group,v in [('all',y),('cold_both',y[y.cold&y.peer_cold]),('still_both',y[y.clean&y.peer_clean])]:
                for col in ('hot','price24','move1','move24'):
                    z=v[v[col].notna()&v['peer_'+col].notna()]
                    delta=z[col]-z['peer_'+col]
                    p=dict(**tag,group=group,metric=col)
                    pairs.append(dict(**p,n=len(z),treated=metric(z[col]),peer=metric(z['peer_'+col]),gap=metric(delta)))
                    for w in intervals(z.hour.to_numpy()//24,lo,hi,delta.to_numpy()):
                        w.pop('index')
                        stats.append(dict(**p,**w))
            for group,v in [('all',x),('cold',x[x.cold]),('still',x[x.clean])]:
                for k,vs in [('imbalance',v.imbalance.abs()),('volume',v.multiple)]:
                    # In-sample percentiles are deliberately not tradeable.
                    label=pd.qcut(vs,10,labels=False,duplicates='drop')
                    for i,w in v.groupby(label,sort=True):
                        grades.append(dict(**tag,group=group,measure=k,decile=int(i)+1,n=len(w),
                            low=vs.loc[w.index].min(),high=vs.loc[w.index].max(),
                            near=metric(w.move1),pre=metric(w.pre24),price1=metric(w.price1),
                            price24=metric(w.price24),net24=metric(w.net24),median_net=median(w.net24),
                            hot=metric(w.hot),jump=metric(w.jump),joint=metric(w.joint)))
                if period=='whole':
                    for year,w in v.groupby('year'):
                        years.append(dict(year=year,group=group,side=side,n=len(w),coins=w.symbol.nunique(),
                             move1=metric(w.move1),pre=metric(w.pre24),price1=metric(w.price1),
                             price24=metric(w.price24),net24=metric(w.net24),median=median(w.net24),
                             hot=metric(w.hot),jump=metric(w.jump),joint=metric(w.joint)))
    put('strength.csv',grades)
    put('paired_cold.csv',pairs)
    put('paired_cold_intervals.csv',stats)
    put('pulse_years.csv',years)
    print('pairs in both directions',len(subset),'grades',len(grades))
if __name__=='__main__':main()
