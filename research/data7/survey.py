"""Audit one trade file per day independently of any Kline-vs-Kline test.
The October 2024 finding in the monthly controls motivated this extra check.
"""
from raw_check import *
OUT=LAB/'results/round7'
def index():
    # Select an inexpensive actively traded contract. The point is to detect market-wide
    # feed failures, not to estimate their prevalence across the asset universe.
    d=inputs('perp')
    v=d[d.quote>0].sort_values(['symbol','time']).copy()
    med=v.groupby('symbol').quote.rolling(30).median().reset_index(level=0,drop=True)
    mask=(v.time>=pd.Timestamp('2020-12-01').value//1000000)&(med>=5.e6)&(v.quote>=1.25e6)&(v.trades>=10000)
    q=v[mask].sort_values(['time','trades','symbol'])
    first=q.drop_duplicates('time')
    grid=pd.date_range('2020-12-01','2026-12-26')
    assert set(first.time)==set(grid.astype('int64')//1000000)
    return q
def todos(d):
    return [(pd.Timestamp(t,unit='ms').strftime('%Y-%m-%d'),x) for x,t in d[['symbol','time']].values]
def survey(task,tag):
    fn=one
    z=jobs(task,fn,workers=4)
    assert len(z)==len(set(task))
    z.sort(key=lambda t:t[0]['url'])
    write(HERE/(tag+'_sources.csv'),[r[0] for r in z])
    df=pd.DataFrame([r[1] for r in z if r[1] is not None])
    store(df,tag+'_fills')
    print(tag,len(df),'raw fills',df.n.sum(),flush=True)
def day():
    a=index().drop_duplicates('time')
    print('daily sample',len(a),a.trades.sum(),flush=True)
    survey(todos(a),'daily')
def scan(tag):
    a=inputs('perp')
    b=pd.read_csv(IN/(tag+'_fills.csv.gz'),na_filter=False).query('side=="perp"')
    j=b.merge(a,on=['symbol','time'],suffixes=['_raw',''],validate='one_to_one')
    j['ratio_gap']=j.taker_raw/j.quote_raw-j.taker/j.quote
    j['trade_gap']=j.trades_raw-j.trades
    j['quote_error']=j.quote_raw/j.quote-1
    j['taker_error']=j.taker_raw/j.taker-1
    j['price_error']=pd.concat([abs(j[k+'_raw']/j[k]-1) for k in ['o','h','l','c']],axis=1).max(axis=1)
    j['date']=pd.to_datetime(j.time,unit='ms')
    j['flag']=j[['quote_error','taker_error','price_error']].abs().max(axis=1)>.0001
    g=j[['date','symbol','time','n','errors','unordered','trade_gap','price_error','quote_error','taker_error','ratio_gap','flag']].copy()
    print(tag,'disagreement',sum(g.flag),'of',len(g),flush=True)
    return g.sort_values(['date','symbol'])
def expand():
    d=scan('daily')
    extra=scan('control')
    s=pd.concat([d,extra])
    v=index()
    a=v[v.time.isin(s.loc[s.flag,'time'])].copy()
    a['rank']=a.groupby('time').cumcount()
    a['total']=a.groupby('time').symbol.transform('size')
    # Confirm on symbols with different turnover.
    a=a[a['rank'].isin([1,2])|(a['rank']==a.total//2)|(a['rank']==a.total//4)]
    print('secondary checks',len(a),a.trades.sum(),flush=True)
    survey(todos(a),'confirm')
def report():
    x=[scan(tag).assign(selection=tag) for tag in ['control','daily','confirm']]
    g=pd.concat(x,ignore_index=True)
    g.to_csv(OUT/'daily_checks.csv',index=False)
    z=g.drop_duplicates(['symbol','time'])
    dates=z.groupby('date').agg(checked=('symbol','size'),conflicts=('flag','sum'),fills=('n','sum'),max_qty_error=('quote_error',lambda q:q.abs().max()))
    print(dates[dates.conflicts>0].to_string(),flush=True)
    dates[dates.conflicts>0].to_csv(OUT/'suspect_dates.csv')
    return z,dates
if __name__=='__main__':
    for action in sys.argv[1:] or ['report']:
        {'daily':day,'expand':expand,'report':report}[action]()
