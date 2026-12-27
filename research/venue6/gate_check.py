"""Gate SDK defines lsr_taker as long/short taker ratio.
Reference: https://github.com/gateio/gateapi-python/blob/master/docs/ContractStat.md
Public Gate flow validation. This is coverage analysis only when complete windows fail on most dates."""
from replay import *
GATE=HERE/'inputs/gate'
def main():
    stats=pd.read_csv(GATE/'stats.csv.gz',na_filter=False)
    bars=pd.read_csv(GATE/'bars.csv.gz',na_filter=False)
    keys=['symbol','time']
    assert not stats.duplicated(keys).any() and not bars.duplicated(keys).any()
    assert stats.time.mod(86400).eq(0).all() and bars.time.mod(86400).eq(0).all()
    d=stats.merge(bars,on=keys,how='outer',validate='one_to_one')
    d['date']=pd.to_datetime(d.time,unit='s')
    d['size']=d.long+d.short
    d['zero']=d['size'].eq(0)&d.volume.gt(0)
    d['positive']=d.long.ge(0)&d.short.gt(0)&d['size'].gt(0)
    d['good_ratio']=d.positive&np.isclose(d.long/d.short,d.ratio,rtol=1.e-6,atol=1.e-8)
    d['good_size']=d.volume.gt(0)&(d['size']/d.volume-1).abs().le(.05)
    d['ok']=d.good_ratio&d.good_size&d.mark.gt(0)
    print('Gate diagnostics',len(stats),len(bars),len(d),d[['zero','positive','good_ratio','good_size','ok']].sum())
    raw=d.groupby('date').agg(rows=('symbol','size'),price=('volume','count'),stats=('long','count'),zero=('zero','sum'),positive=('positive','sum'),
                            ratio_ok=('good_ratio','sum'),volume_ok=('good_size','sum'),valid=('ok','sum'))
    raw.to_csv(HERE/'gate_daily.csv')
    b=Exchange('union')
    x=Bybit(b.idx)
    base,cap=perp_gate(x)
    cv,_=orderflow(b)
    def wide(k):return d.pivot(index='date',columns='symbol',values=k).reindex_like(x.fc)
    match=(x.fc/align(b.fc,x.fc)-1).abs().le(.10)
    comparable=(wide('mark')/x.fc-1).abs().le(.10)
    valid=wide('ok').eq(True)&comparable
    length=14
    pair=valid.rolling(length).sum().eq(length)
    num=wide('long')-wide('short')
    flow=num.where(valid).rolling(length).sum()/wide('size').where(valid).rolling(length).sum()
    assert flow.notna().equals(pair)
    # D-1 observations available on D. Only rows with D+2 execution within the evaluation interval.
    end=pd.Timestamp('2026-12-26')
    dates=pd.date_range('2026-08-01',end)
    f=flow.shift()
    cn=align(cv.shift(),x.fc)
    gate=base.where(match&f.notna()&cn.notna())
    top=gate.rank(axis=1,ascending=False,method='first').le(36)&cap
    num=top.sum(axis=1)
    result=pd.DataFrame(dict(raw_windows=pair.shift(1).sum(axis=1),qualified=num,tradable=num.ge(10),
                  rank_correlation=f.where(top).rank(axis=1).corrwith(cn.where(top).rank(axis=1),axis=1).where(num.ge(10))))
    q=result.loc[dates-pd.Timedelta(days=2)].copy()
    q.index=dates
    q.index.name='execution_day'
    q.to_csv(HERE/'gate_coverage.csv')
    print('Gate test coverage',q.shape,'tradable',q.tradable.sum(),'maximum',q.qualified.max(),'median',q.qualified.median(),'rank corr',q.rank_correlation.median())
    assert len(q)==148
    if q.tradable.mean()<.5:
        print('Insufficient coverage on most dates, returns withheld.')
    else:
        raise ValueError('Coverage sufficient, full comparative backtest required.')
if __name__=='__main__':main()
