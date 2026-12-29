"""Count distinct first days. Subsequent heat is a label, never an input to an order."""
from diagnostics11 import *
def main():
    m=Day();s=Signals(m)
    cold=s.cases['flow'][0]
    d,j=np.nonzero(cold&(np.arange(m.t)[:,None]>=m.start-2)&(np.arange(m.t)[:,None]+7<m.t))
    hits=s.hot[d[:,None]+np.arange(1,8),j[:,None]]
    yes=hits.sum(1)>=2
    first=d+1+np.argmax(hits,axis=1)
    hot=np.full(m.shape,-1,dtype='i')
    hot[d[yes],j[yes]]=first[yes]
    raw=read(OUT/'pulse_events.csv.gz')
    print('deriving hourly rank for alerts')
    hour=pulse_context(m,Hours(m),raw)
    labels=read(OUT/'events.csv.gz')
    rows=[]
    for period in ('whole','late'):
        lo,hi=m.span(period)
        start=lo-2
        eligible=yes&(d>=start)&(d+7<=hi)
        codes=set((first[eligible]*m.n+j[eligible]).tolist())
        assert len(codes)==int(read(OUT/'recall.csv').query("method=='early' and period==@period").episodes.iloc[0])
        def summarize(name,subset,alerts,ids,signal,execution,price,observed):
            key=hot[alerts,ids]
            known=(alerts>=start)&(alerts+7<=hi)&(signal>=24*lo if name.startswith('pulse') else alerts>=start)&observed
            for cut in ('recorded','before_day','order_before_day'):
                # The closing label in the primary report can be known a day after volume took off.
                # This stricter attribution disallows claiming to discover a coin on the hot day itself.
                t=(key+1)*24 if cut=='recorded' else key*24
                clock=execution if cut=='order_before_day' else signal
                valid=known&(key>=0)&(clock<t if cut!='recorded' else clock<=t)
                codes_hit=key[valid]*m.n+ids[valid]
                k=np.unique(codes_hit)
                assert set(k.tolist()).issubset(codes)
                lead=np.asarray(t[valid]-clock[valid],float)
                if len(k):
                    _,pos=np.unique(codes_hit,return_index=True)
                    typical=np.median(lead[pos])
                    mean_net=np.nanmean(price[valid][pos])
                else:typical=mean_net=np.nan
                rows.append(dict(period=period,method=name,subset=subset,cut=cut,n=int(known.sum()),
                         hits=int(valid.sum()),episodes=len(codes),found=len(k),recall=len(k)/len(codes),
                         median_hours=typical,conditional_net=mean_net))
        for name in ['flow','amount','early','absorb','rising','weak']:
            z=labels[(labels.name==name)&(labels['style']=='cooldown')].sort_values(['hour','id'])
            obs=z.d.to_numpy()
            summarize(name,'daily',obs,z.id.to_numpy(),z.hour.to_numpy(),z.hour.to_numpy()+26,
                      z.net.where(obs+9<=hi).to_numpy(),np.ones(len(z),bool))
        for side in ['L','S']:
            for group,col in [('cold','cold'),('still','clean')]:
                z=hour[(hour.sign==side)&hour[col]].sort_values(['hour','symbol'])
                ids=pd.Index(m.symbols).get_indexer(z.symbol)
                t=z.hour.to_numpy()
                # Intersect pre-existing daily opportunities to share exactly the 751-episode denominator.
                day=t//24-1
                summarize('pulse_'+side,group,day,ids,t,t+1,z.net24.to_numpy(),cold[day,ids])
    put('episode_timing.csv',rows)
    print('catalog',len(rows))
if __name__=='__main__':main()
