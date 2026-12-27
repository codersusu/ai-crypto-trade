"""Diagnostic only: randomly misalign pre-existing broad gates. Never use a shifted rule in a portfolio."""
from study6 import *

def ungated(m):
    c=m.sc;q=m.sq;r=c.pct_change(fill_method=None)
    vol=r.rolling(21).std().clip(lower=.009)
    liq=q.rolling(30).median()
    ok=(c.rolling(90).count()==90)&(liq>=2.e6)&(q>=5.e5)
    top=liq.where(ok).rank(axis=1,ascending=False,method='first')<=40
    vol=vol.where(top).values
    ids=np.argsort(vol,axis=1,kind='stable')[:,:3]
    assert np.isfinite(col(vol,ids)[m.idx>='2020-12-01']).all()
    raw=np.ones(ids.shape)/3
    raw[~np.isfinite(col(vol,ids)).all(axis=1)]=0.
    i,w=net((ids,raw),7,m.n)
    z=np.zeros((len(w),21))
    for j in range(21):
        z[j:,j]=(np.nan_to_num(col(r.values[:m.t-j],i[j:]))*w[j:]).sum(axis=1)
    scale=np.minimum(1.,.25/np.maximum(np.std(z,axis=1,ddof=1)*np.sqrt(365),.12))
    return i,w*scale[:,None]
def test():
    m=Exchange('union');d=common(m);sp,market=spot_model(m);u=Universe(m,d,'top36')
    gate=(market.btc100&(market.breadth>=.50)).to_numpy()
    si,sw=ungated(m)
    np.testing.assert_array_equal(si,sp[0][0]);np.testing.assert_allclose(sw*gate[:,None],sp[0][1])
    rng=np.random.default_rng(606)
    lines=[];summary=[]
    exp=pd.read_csv(R6/'scenarios.csv').query("scenario=='base'").set_index(['name','cap','period'])
    for period in ['whole','late']:
        start,end=[m.idx.get_loc(v)-2 for v in WINDOWS[period]]
        ix=slice(start,end+1)
        offsets=rng.choice(np.arange(1,end-start+1),199,replace=False)
        for family,p in [('flow_ref',Plan()),('mix_ref',Plan(long='spotMix')),('mix10_ref',Plan(long='spotMix',limit=.10))]:
            print('gate',period,family,flush=True)
            fi,fw=u.plan(p)
            ids=np.column_stack([fi,si]).astype('i')
            def evaluate(tag,offset,ls,spot):
                w=np.column_stack([fw*ls[:,None],sw*spot[:,None]])
                for cap in CAPITALS:
                    z=m.run((ids,w),1,WINDOWS[period],cap=cap)
                    lines.append(dict(name=family,period=period,cap=cap,kind=tag,offset=int(offset),**z))
                    if tag=='observed':
                        np.testing.assert_allclose(z['final'],exp.loc[(family,cap,period),'final'],atol=1.e-6,rtol=1.e-9)
            x=gate*.4;one=np.ones(m.t)
            evaluate('observed',0,1-x,x)
            evaluate('cash',0,1-x,one*0)
            evaluate('standalone',0,one,one*0)
            evaluate('fixed',0,.6*one,x)
            for k in offsets:
                altered=x.copy()
                altered[ix]=np.roll(x[ix],k)
                assert np.count_nonzero(altered[ix])==np.count_nonzero(x[ix])
                evaluate('shift',k,1-altered,altered)
    table=pd.DataFrame(lines)
    table.to_csv(R6/'placebo.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for (period,name,cap),f in table.groupby(['period','name','cap']):
        zz=f[f.kind!='shift'].set_index('kind')
        y=f[f.kind=='shift']
        r=zz.loc['observed']
        assert len(y)==199
        summary.append(dict(name=name,period=period,cap=cap,**zz.cagr.to_dict(),median=y.cagr.median(),p05=y.cagr.quantile(.05),p95=y.cagr.quantile(.95),
           beat=(y.cagr>=r.cagr).sum(),safer=(y.dd<=r.dd).sum(),joint=((y.dd<=r.dd)&(y.cagr>=r.cagr)).sum(),ruin=y.ruin.sum()))
    pd.DataFrame(summary).to_csv(R6/'placebo_summary.csv',index=False)
if __name__=='__main__':test()
