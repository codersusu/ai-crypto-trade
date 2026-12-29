"""Link alerts to first fills and subsequent P&L without crediting hindsight as an entry signal."""
from engine11 import *
from diagnostics11 import pulse_context
def trades(m,r):
    a=pd.DataFrame(r.trades,columns=X)
    a[['ts','id']]=a[['ts','id']].astype(int)
    a.sort_values(['id','ts'],inplace=True)
    a.reset_index(drop=True,inplace=True)
    a['round']=(a.before==0).cumsum()
    assert a['round'].min()==1
    a['principal']=a.change*a.price_fill
    a['open_usd']=np.where(a.before==0,abs(a.principal),0.)
    a['buy']=np.where(a.kind==1,abs(a.principal),0.)
    # Per-unit cumulative funding including the endpoint. Execution follows each settlement.
    e=m.pay
    f=np.bincount(e.row*24+e.hour,weights=e.rate*e.settle,minlength=len(m.keys)*24).reshape(-1,24)
    f=np.cumsum(f,axis=1)
    carry=np.vstack([np.zeros((1,m.n)),m.funding.cumsum(0)])
    def paid(t,j):
        d,hr=divmod(t,24)
        row=m.addr[d,j]
        assert (row>=0).all()
        return f[row,hr]+carry[d,j]
    end=(r.end+1)*24-1
    t=a.ts.to_numpy()-np.asarray(a.kind==2,dtype='i')
    j=a.id.to_numpy()
    p=paid(t,j)
    days=np.where(a.after!=0,np.roll(t,-1),t)
    final=np.r_[(np.diff(j)!=0),True]&(a.after.to_numpy()!=0.)
    days[final]=end
    current=a.after.to_numpy()
    a['fund']=current*(p-paid(days,j))
    a['cash']=-a.principal+np.where(final,m.mark[r.end,j]*current,0.)
    pairs=a.groupby('round',as_index=False).agg(id=('id','first'),entry=('ts','first'),last=('ts','last'),
           start=('open_usd','first'),increases=('buy','sum'),after=('after','last'),size=('change','first'),
           gross=('cash','sum'),fee=('cost','sum'),fund=('fund','sum'),fills=('id','size'))
    pairs['duration']=np.where(pairs.after==0.,pairs['last'],end)-pairs.entry
    pairs['net']=pairs.gross+pairs.fund-pairs.fee
    pairs['unit']=pairs.net/pairs.increases
    np.testing.assert_allclose(pairs.net.sum(),r.series('nav')[-1]-CAP,rtol=0.,atol=1.e-6)
    return pairs

def main():
    g=load_engine();m=g.m
    s=Signals(m)
    a=read(OUT/'pulse_events.csv.gz')
    p=pulse_context(m,Hours(m),a)
    p['id']=pd.Index(m.symbols).get_indexer(p.symbol)
    d,j=np.nonzero(s.cases['flow'][0]&(np.arange(m.t)[:,None]>=m.start-2)&(np.arange(m.t)[:,None]+7<m.t))
    hits=s.hot[d[:,None]+np.arange(1,8),j[:,None]]
    yes=hits.sum(1)>=2
    first=d+1+np.argmax(hits,axis=1)
    hot=np.full(m.shape,-1,dtype='i')
    hot[d[yes],j[yes]]=first[yes]
    total=len(np.unique(first[yes]*m.n+j[yes]))
    details=[];reports=[]
    for name in ['fast1_L','fast1_S','fast1_B','early_L','earlyNow_L','fade_S','outside_B']:
        c=CASES_BY_ID[name]
        r=g.run(c,trace=True)
        a=trades(m,r)
        book=g.books[name_for(c)]
        daily=book.daily
        a['hour']=a.entry-(26 if daily else 1)
        a['symbol']=m.symbols[a.id.to_numpy()]
        a['side']=np.where(a['size']>0,'L','S')
        a['name']=name
        for side,z in a.groupby('side'):
            z=z.copy()
            z['rank']=z.net.rank(ascending=False,method='first')
            details.append(z[(z['rank']<=5)|(z['rank']>len(z)-5)])
            rows=dict(name=name,side=side,n=len(z),gross=z.gross.sum(),fee=z.fee.sum(),fund=z.fund.sum(),
                 net=z.net.sum(),winner_pct=(z.net>0).mean(),median_net=z.net.median(),
                 avg_hold=z.duration.mean(),median_hold=z.duration.median(),hold95=z.duration.quantile(.95),
                 max_hold=z.duration.max(),beyond24=(z.duration>24).sum(),unfinished=(z.after!=0).sum())
            reports.append(rows)
    put('round_trips.csv',reports)
    put('extremes.csv',pd.concat(details,ignore_index=True))
    capture=[]
    for side in ['L','S']:
        for name in ('fast1_'+side,'fast1_B'):
            c=CASES_BY_ID[name];b=g.books[name_for(c)]
            r=g.run(c,trace=True)
            a=trades(m,r)
            first=a[(a['size']>0) if side=='L' else (a['size']<0)].copy()
            first['hour']=first.entry-1
            targets=b.long if side=='L' else b.short
            start=b.starts[:,:b.long.shape[1]] if side=='L' else b.starts[:,b.long.shape[1]:]
            rows,k=np.nonzero(start==b.times[:,None])
            selected=pd.DataFrame(dict(hour=b.times[rows],id=targets[rows,k],selected=True))
            z=p[p.sign==side].merge(selected,on=['hour','id'],how='left',validate='one_to_one')
            z=z.merge(first,on=['hour','id'],how='left',validate='one_to_one')
            days=z.hour.to_numpy()//24-1
            idx=z.id.to_numpy()
            valid=s.cases['flow'][0][days,idx]&(days+7<m.t)
            first_day=hot[days,idx]
            z['first_day']=first_day
            z['episode']=first_day*m.n+idx
            z['precedes']=first_day*24>z.hour+1
            for group,col in [('cold','cold'),('still','clean')]:
                candidates=z[valid&z[col]].copy()
                for state,select in [('observed',np.ones(len(candidates),bool)),
                                     ('scheduled',candidates.selected.notna()),
                                     ('opened',candidates.selected.notna()&candidates.entry.notna())]:
                    y=candidates[select]
                    win=y[y.precedes]
                    miss=y[~y.precedes]
                    item=dict(name=name,side=side,group=group,state=state,n=len(y),hit=len(win),
                         found=win.episode.nunique(),rate=y.precedes.mean(),episodes=total,
                         lead_h=(win.first_day*24-win.hour-1).median())
                    if state=='opened':
                        item.update(net=y.net.sum(),net_if_hit=win.net.sum(),net_if_miss=miss.net.sum(),
                              unit=y.unit.mean(),unit_hit=win.unit.mean(),unit_miss=miss.unit.mean(),
                              gross=y.gross.sum(),fee=y.fee.sum(),fund=y.fund.sum())
                    capture.append(item)
    put('capture.csv',capture)
    print('account capture',len(capture))
if __name__=='__main__':main()
