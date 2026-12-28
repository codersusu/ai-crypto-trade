"""Build the offline report directly from verified daily account summaries."""
from verify import *
NAMES=['focus','fixed','core','core_broad']
def weekly(source):
    a=source.sort_values('date').copy()
    a['dd']=a.nav/a.nav.cummax().clip(lower=a.cap.iloc[0])-1.
    a['exposure']=a.gross/a.nav
    a['stamp']=a.date.dt.to_period('W-TUE')
    return a.groupby('stamp').agg(day=('date','max'),nav=('nav','last'),dd=('dd','min'),exposure=('exposure','mean'))
def main():
    z=read('strategies').set_index(KEY)
    sig=read('signals.csv.gz',parse_dates=['date']).set_index('date')
    sig=sig[['focus_'+k for k in LEGS]].shift(2)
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
                track.append([b.nav.round(2).tolist(),(100*b.dd).round(2).tolist(),(100*b.exposure).round(2).tolist()])
            weekly_budget=(sig.loc[b.day]*100).round(1).to_numpy()
            match(weekly_budget.sum(axis=1),100.)
            data[c][period]=dict(summary=controls,values=track,dates=b.day.dt.strftime('%Y-%m-%d').tolist(),
                               focus=weekly_budget.tolist())
    base=Path(__file__).parent
    template=(base/'manager.html.in').read_text()
    content=template.replace('ROUND_SEVEN_DATA',json.dumps(data,allow_nan=False,separators=(',',':')))
    assert len(content.encode())<1000000
    wrapper=(base/'report.html.in').read_text()
    (DIR/'manager.html').write_text(wrapper.replace('MANAGER_FRAGMENT',content))
    if '--fragment' in sys.argv:(DIR/'allocation.html').write_text(content)
if __name__=='__main__':main()
