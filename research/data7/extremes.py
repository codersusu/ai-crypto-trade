"""Verify expensive funding observations against the actual settlement minute.
The displayed venue settlement stays unchanged even where point samples differ.
"""
from gap_marks import *
from edges import read7
def source(file):
    x=pd.read_csv(file,na_filter=False)
    ids,labels=pd.factorize(x.symbol)
    with np.load(IN/'event_hours.npz') as data:
        np.testing.assert_array_equal(data['symbols'],np.array(list(labels)))
        np.testing.assert_array_equal(data['keys'],ids*1000000+x.time.values//HOUR)
        x['hourly']=data['price']
    x['high_rate']=x.rate.abs()>.005
    x['large_gap']=(x.hourly>0)&((x.hourly/x.mark-1).abs()>.01)
    return x[x.high_rate|x.large_gap].copy()
def thin(pair):
    meta,obs=sample(pair)[0]
    # The first mark minute in each hour, and the preceding minute when present.
    subset=[u for u in obs if u[1]%HOUR in (0,HOUR-60000)]
    return [(meta,subset)]
def download(file):
    x=source(file)
    items=set((s,int(t//DAY*DAY)) for s,t in zip(x.symbol,x.time))
    items.update((s,int(t-DAY)) for s,t in zip(x.symbol,x.time) if not t%DAY)
    print('extreme settlement prices',len(x),'day files',len(items),flush=True)
    records=jobs(items,thin,workers=4)
    assert len(records)==len(items)
    write(HERE/'extreme_mark_sources.csv',sorted([r[0] for r in records],key=lambda t:t['url']))
    m=pd.DataFrame([v for t in records for v in t[1]],columns='symbol time o h l c'.split())
    m=m.drop_duplicates().sort_values(['symbol','time'])
    assert not m.duplicated(['symbol','time']).any()
    store(m,'extreme_minutes')
    print('retained observations',len(m),flush=True)
def report(file):
    x=source(file)
    y=read7('extreme_minutes')
    m=y[y.time%HOUR==0]
    prior=y[y.time%HOUR!=0].copy()
    prior.time+=60000
    z=x.merge(m,on=['symbol','time'],how='left',validate='one_to_one')
    z=z.merge(prior[['symbol','time','c']].rename(columns={'c':'previous'}),on=['symbol','time'],how='left',validate='one_to_one')
    z['utc']=pd.to_datetime(z.time,unit='ms')
    z['year']=z.utc.dt.year
    z['known']=z.o.notna()
    z['step']=(z.o/z.mark-1.).abs()
    z['outside']=(z.mark>z.h*1.001)|(z.mark<z.l*.999)
    z['prior_backs']=np.isclose(z.previous,z.mark,rtol=.001,atol=1.e-10)
    z['unexplained']=z.outside&~z.prior_backs
    z['over1pct']=z.step>.01
    z['unknown']=~z.known
    # Because marks are sampled and settlement is instantaneous, differences are diagnostics.
    out=LAB/'results/round7'
    g=z.groupby(['restored','high_rate','year','estimate']).agg(events=('time','size'),match=('known','sum'),
        unknown=('unknown','sum'),med_error=('step','median'),p99=('step',lambda q:q.quantile(.99)),largest=('step','max'),
        over1pct=('over1pct','sum'),outside_10bp=('outside','sum'),unexplained=('unexplained','sum'))
    g.to_csv(out/'extreme_minutes.csv')
    bad=z[z.unexplained|z.over1pct|z.unknown]
    bad[['symbol','utc','rate','restored','estimate','high_rate','large_gap','step','outside','prior_backs','unknown']].to_csv(
          out/'extreme_differences.csv',index=False)
    print(z.groupby('high_rate')[['known','unknown','outside','over1pct','unexplained']].sum().to_string())
if __name__=='__main__':
    file=Path(sys.argv[2]) if len(sys.argv)>2 else LAB/'cache/round7/fund.csv'
    if 'collect' in sys.argv:download(file)
    else:report(file)
