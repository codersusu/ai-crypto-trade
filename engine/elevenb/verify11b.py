"""Account-level checks from repository tables, without market caches."""
from stats11b import *
from base11 import OUT,START,LATE,END


def verify():
    a=read(DEST/'accounts.csv.gz')
    assert len(a)==153*(49+2*len(TESTS)+2)
    assert a.groupby('name').size().eq(75).all()
    assert a[['miss','gaps','stale']].fillna(1).eq(0).all().all()
    assert a.final.gt(0.).all() and a.dd.between(0.,1.).all()
    def exact(x,y):
        np.testing.assert_allclose(x,y,rtol=1.e-10,atol=2.e-7)
    exact(a.final,CAP+a.price+a.fund)
    exact(a.cagr,np.expm1(np.log(a.final/CAP)*365./a.days))
    exact(np.log1p(a.cagr),a.opt_base+a.opt_fund)
    q=read(DEST/'audit.csv.gz')
    keys=['name','period','test']
    checked=a[a.period.isin(['late','whole'])&a.test.eq('base') | (a.period.eq('whole')&a.test.eq('joint'))]
    audit=q.merge(checked,on=keys,validate='1:1')
    assert len(q)==len(audit)==153*3
    assert (q[['gap','mismatch']]==0).all().all()
    assert q.filter(regex='_err').abs().max().max()<2.e-6
    exact(audit.fills,audit.trades+audit.forced)
    n=read(DEST/'nav.csv.gz')
    k=['name','period','day']
    assert len(n)==153*(2186+725)
    ref=read(OUT/'nav.csv.gz',usecols=k+['nav'])
    def subset(f):return f[f.name.isin(CONTROLS)].set_index(k).sort_index()
    pd.testing.assert_frame_equal(subset(n),subset(ref),check_exact=True)
    b=a[a.test=='base'].set_index(['name','period'])
    years=read(DEST/'years.csv').set_index(['name','year'])
    assert len(years)==153*6
    for (name,p),g in n.groupby(['name','period']):
        r=b.loc[(name,p)]
        values=g.nav.to_numpy()
        assert len(values)==r.days and (np.diff(g.day)==1).all()
        exact([values[-1],(1-values/np.maximum.accumulate(np.r_[CAP,values])[1:]).max()],
              [r.final,r.dd])
        if p=='whole':
            d=pd.date_range(START,END)
            prev=np.r_[CAP,values[:-1]]
            for y in range(2021,2027):
                take=d.year==y
                row=years.loc[(name,y)]
                exact([prev[take][0],values[take][-1],values[take][-1]/prev[take][0]-1,take.sum()],
                      [row.start,row.end,row.ret,row.days])
    sides=read(DEST/'sides.csv.gz')
    assert len(sides)==70*8 and not sides.duplicated(['name','year','period']).any()
    exact(sides.long_net+sides.short_net,sides.end-sides.start)
    exact((sides.long_rate+sides.short_rate)*sides.start,sides.end-sides.start)
    totals=sides.groupby(['name','period'])[['long_net','short_net','done','requested']].sum()
    assert len(totals)==140
    for field in totals:exact(totals[field],b.loc[totals.index,field])
    risk=read(DEST/'margin.csv').set_index(['name','period'])
    assert risk.index.is_unique and len(risk)==140
    exact(risk.slack,b.loc[risk.index,'slack'])
    attribution=read(DEST/'attribution.csv.gz')
    sums=attribution.groupby(['name','period'])[['pnl','lognet','funding','lnet','snet']].sum()
    assert len(sums)==12
    source=b.loc[sums.index]
    exact(source.final,sums.pnl+CAP)
    exact(np.log1p(source.cagr),sums.lognet)
    exact(source.fund,sums.funding)
    exact(source.long_net,sums.lnet)
    exact(source.short_net,sums.snet)
    out=derive()
    for path,t in out.items():
        pd.testing.assert_frame_equal(t,read(DEST/path),check_dtype=False)
    decision=out['decision.csv'].set_index('name')
    for r in out['intervals.csv'].itertuples():
        exact(r.delta,decision.loc[r.name,r.period]-decision.loc[r.reference,r.period])
    print('Futures checks passed',len(a),'accounts',len(q),'independent reconciliations',len(n),'NAVs')
    print('Pass return, all, promotion',decision[['pass_return','pass_all','candidate']].sum().tolist())


if __name__=='__main__':verify()
