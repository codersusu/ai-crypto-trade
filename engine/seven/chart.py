"""Build the offline report directly from verified daily account summaries."""
from verify import *
NAMES=['focus','fixed','core','core_broad']
def weekly(source):
    a=source.sort_values('date').copy()
    a['dd']=a.nav/a.nav.cummax().clip(lower=a.cap.iloc[0])-1.
    a['exposure']=a.gross/a.nav
    a['short']=((a.gross-a.net)*.5/a.nav).clip(lower=0.)
    a['stamp']=a.date.dt.to_period('W-TUE')
    return a.groupby('stamp').agg(day=('date','max'),nav=('nav','last'),dd=('dd','min'),exposure=('exposure','mean'),short=('short','mean'))
def monday_decisions(sig,dates,weights):
    # Show the inputs that were available when the manager chose this week,
    # not a score at the end of the plotted week.
    d=dates-pd.Timedelta(days=2)
    decision=d-pd.to_timedelta(d.dt.dayofweek,unit='D')
    q=sig.loc[decision]
    np.testing.assert_array_equal(q.index.dayofweek,0)
    scores=q[['score_'+k for k in LEGS[:-1]]].to_numpy()
    possible=q[['possible_'+k for k in LEGS[1:-1]]].to_numpy()
    match(q[['focus_'+k for k in LEGS]].values*100.,weights)
    res=[]
    for (t,row),s,ok,w in zip(q.iterrows(),scores,possible,weights):
        j=np.where(ok,s[1:],0.).round(12).argmax()+1
        assert ok[j-1]
        assert bool(w[j]>0.)==bool(round(s[j],12)>=.60 and round(s[j]-s[0],12)>=.05)
        res.append([t.strftime('%Y-%m-%d'),round(s[0]*100,1),int(j),round(s[j]*100,1),int(row.btc100),round(row.breadth*100,1)])
    return res
def main():
    z=read('strategies').set_index(KEY)
    raw=read('signals.csv.gz',parse_dates=['date']).set_index('date')
    sig=raw[['focus_'+k for k in LEGS]].shift(2)
    data={}
    for c in [100,1000,10000]:
        p=read(f'daily_{c}.csv.gz',parse_dates=['date'])
        data[c]={}
        for period in ['late','post','whole']:
            controls=[];track=[]
            for name in NAMES:
                d=p[(p.period==period)&(p.name==name)]
                metric=z.loc[name,c,period]
                b=weekly(d)
                match(b.nav.iloc[-1],metric.final)
                match(b.dd.min(),-metric.dd)
                controls.append([round(metric.cagr*100,2),round(-metric.dd*100,2),round(metric.gross*100,2)])
                track.append([b.nav.round(2).tolist(),(100*b.dd).round(2).tolist(),(100*b.exposure).round(2).tolist(),(100*b.short).round(2).tolist()])
            weekly_budget=(sig.loc[b.day]*100).round(1).to_numpy()
            match(weekly_budget.sum(axis=1),100.)
            data[c][period]=dict(summary=controls,values=track,dates=b.day.dt.strftime('%Y-%m-%d').tolist(),
                               focus=weekly_budget.tolist(),signals=monday_decisions(raw,b.day,weekly_budget))
    base=Path(__file__).parent
    template=(base/'manager.html.in').read_text()
    content=template.replace('ROUND_SEVEN_DATA',json.dumps(data,allow_nan=False,separators=(',',':')))
    assert len(content.encode())<1000000
    wrapper=(base/'report.html.in').read_text()
    (DIR/'manager.html').write_text(wrapper.replace('MANAGER_FRAGMENT',content))
    if '--fragment' in sys.argv:(DIR/'allocation.html').write_text(content)
if __name__=='__main__':main()
