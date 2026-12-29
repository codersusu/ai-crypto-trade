"""Audit what an earlier signal really preceded, on the predetermined cold cohort.
No trading rule reads forward ranks, labels or P&L. All joined entries are actual simulated fills.
"""
from capture11 import trades
from engine11 import *

def seen(m,h):
    # For UTC hr q, last 24 complete bars end with q-1. Missing prints contribute
    # zero *reported volume* to this diagnostic. They can never allow a trade.
    ranks24=np.zeros((m.t*24+1,m.n),dtype='i2')
    for day in range(m.start-9,m.t):
        ids=m.addr[day-1:day+1].T
        values=h.quote[ids].copy()
        values[ids<0]=0.
        amount=np.nancumsum(np.column_stack([np.zeros(m.n),values.reshape(m.n,48)]),axis=1)
        total=(amount[:,25:]-amount[:,1:25]).T
        ranks24[day*24+1:day*24+25]=ranks(total,total>0.)
    return ranks24

def link(m,s,g,balance,rolling,side):
    name='fast1_'+side
    tape=trades(m,g.run(name,trace=True))
    b=g.books[name_for(CASES_BY_ID[name])]
    assert len(tape)>0
    z=balance[(balance.sign==side)&balance.cold].copy()
    jj=pd.Index(m.symbols).get_indexer(z.symbol)
    t=z.hour.to_numpy()
    d=t//24-1
    current=rolling[t,jj]
    keep=(current>72)&s.cases['flow'][0][d,jj]&(d+7<m.t)
    t=t[keep];j=jj[keep];d=d[keep]
    assert (j>=0).all()
    z=z[keep].reset_index(drop=True)
    a=b.long if side=='L' else b.short
    k=slice(0,b.long.shape[1]) if side=='L' else slice(b.long.shape[1],None)
    selected=((a[t-b.times[0]]==j[:,None])&(b.starts[t-b.times[0],k]==t[:,None])).any(1)
    hits=s.hot[d[:,None]+np.arange(1,8),j[:,None]]
    first=d+np.argmax(hits,axis=1)+1
    precedes=(hits.sum(1)>=2)&(t+1<first*24)
    entry=t+1
    # Check every reported hourly cut in the preceding seven days, not only UTC closes.
    prior=rolling[t[:,None]-np.arange(168),j[:,None]]
    quiet=(prior>72).all(1)
    lead=np.full(len(z),-1,dtype='i')
    for off in range(1,169):
        active=precedes&(lead<0)&(t+off<=(first+1)*24)
        if not active.any():break
        jx=np.flatnonzero(active)
        positions=rolling[t[jx]+off,j[jx]]
        lead[jx[(positions>0)&(positions<=36)]]=off
    actual=tape.set_index(['entry','id']).reindex(pd.MultiIndex.from_arrays([entry,j]))
    actual.index=z.index
    opened=selected&actual['size'].notna().to_numpy()
    assert ((actual.loc[opened,'size']>0)==(side=='L')).all()
    known_day=pd.Series(m.date[first].strftime('%Y-%m-%d')).where(precedes)
    z=z[['symbol','hour','sign','rank','imbalance','multiple','amount','price24','fund24','net24','jump']].copy()
    z['trigger_utc']=m.datehour(t)
    z['rolling_rank']=current[keep]
    z['quiet_168']=quiet
    z['selected']=selected
    z['opened']=opened
    z['first_day']=known_day
    z['before_day']=precedes
    z['lead_from_window']=np.where(precedes,first*24-entry,np.nan)
    z['cross_after_signal']=np.where(lead>0,lead,np.nan)
    z['first_36_after_window']=precedes&(lead>2)
    for col in ['start','duration','gross','fee','fund','net','unit']:
        z[col]=actual[col].where(opened)
    z['position_closed']=opened&(actual.after==0.)
    z['closed_by_cross']=z.position_closed&(z.duration+2<=z.cross_after_signal)
    rows=[]
    for group,mask in [('still',np.ones(len(z),bool)),('all_168',quiet)]:
        for state,chosen in [('observed',np.ones(len(z),bool)),('scheduled',selected),('opened',opened)]:
            v=z[mask&chosen]
            w=v[v.before_day]
            x=w[w.first_36_after_window]
            row=dict(name=name,group=group,state=state,n=len(v),hits=len(w),
                  episodes=len(w.drop_duplicates(['symbol','first_day'])),after_fill=len(x),
                  crossed_by_fill=int((w.cross_after_signal<=2).sum()),not_seen=int(w.cross_after_signal.isna().sum()),
                  median_hours_from_trigger=w.cross_after_signal.median(),
                  after_24=int((w.cross_after_signal>25).sum()))
            if state=='opened':
                row.update(net=v.net.sum(),hit_net=w.net.sum(),miss_net=v[~v.before_day].net.sum(),
                        hit_gross=w.gross.sum(),hit_fee=w.fee.sum(),hit_fund=w.fund.sum(),
                        hit_median=w.unit.median(),hit_win=(w.net>0).mean(),
                        exited=w.closed_by_cross.sum(),only_after_fill=x.net.sum())
            rows.append(row)
    return z,rows

def main():
    g=load_engine()
    m=g.m;s=Signals(m)
    rank=seen(m,Hours(m))
    events=read(OUT/'pulse_events.csv.gz')
    frames=[];rows=[]
    for side in ['L','S']:
        data,summary=link(m,s,g,events,rank,side)
        if side=='L':frames.append(data)
        rows+=summary
    summary=pd.DataFrame(rows)
    original=read(OUT/'capture.csv').query("name!='fast1_B'")
    key=['name','group','state']
    both=summary.merge(original,on=key,validate='one_to_one')
    assert len(both)==6
    for a,b in [('n_x','n_y'),('hits','hit'),('episodes_x','found'),('hit_net','net_if_hit'),
                ('miss_net','net_if_miss'),('net_x','net_y')]:
        np.testing.assert_allclose(both[a],both[b],rtol=0.,atol=1.e-7,equal_nan=True)
    assert (summary.after_fill+summary.crossed_by_fill+summary.not_seen==summary.hits).all()
    put('alert_check.csv',summary)
    put('alert_trace.csv.gz',pd.concat(frames,ignore_index=True))
    print(summary.query("state=='opened'").round(4).to_string(index=False))
if __name__=='__main__':main()
