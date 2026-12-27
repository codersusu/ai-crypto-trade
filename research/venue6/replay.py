"""Bybit transfer of Binance flow, paired targets and local portfolios.
Offline usage: python3 replay.py [repo root]. No accounts and no network.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parents[1]
sys.path.insert(0,str(ROOT/'engine'))
from core import Exchange,net,np,pd
from factors import Universe,Plan,flow,index_frame,replace,col
from manager import combine
from round6 import target_plans,MAIN,book,weak_order
from audit import replay
IN=HERE/'inputs/frozen'
PERIOD=('2025-01-01','2026-12-26')
CUT='2025-12-31'
CAPITAL=(100,1000,10000)

class Bybit(Exchange):
    """Same price buffers and funding convention as core.Exchange."""
    def __init__(self,index):
        self.idx=idx=index
        self.t=len(index)
        def read(name):
            return pd.read_csv(IN/name,keep_default_na=False,na_values=[''])
        s=read('spot_rules.csv').set_index('symbol')
        p=read('perp_rules.csv').set_index('symbol')
        self.original=p['sample'].to_numpy()
        self.symbol=list('s.'+s.index)+list('p.'+p.index)
        self.s,self.n=len(s),len(s)+len(p)
        assert s.index.is_monotonic_increasing and p.index.is_monotonic_increasing
        def spec(d,kind):
            u=d[['minimum','step','max_market_qty']].copy()
            u['kind']=kind
            assert np.isfinite(u).all().all() and (u.step>0).all() and (u.max_market_qty>0).all()
            return u
        self.rules=np.ascontiguousarray(pd.concat([spec(s,0),spec(p,1)]).values,dtype='d')
        self.buf=np.zeros((7,self.t,self.n))
        def valid(b):return b[(b.quote>0)&(b.l>0)&(b.h>=b[['o','l','c']].max(axis=1))&(b.l<=b[['o','c']].min(axis=1))].copy()
        def S(b,k):return b.pivot(index='date',columns='symbol',values=k).reindex(index=idx,columns=s.index)
        def F(b,k):return b.pivot(index='date',columns='symbol',values=k).reindex(index=idx,columns=p.index)
        d=valid(read('spot.csv.gz'));d['date']=pd.to_datetime(d.date)
        a,b,c=[read(k+'.csv.gz') for k in ('price','mark','fund')]
        for v in (a,b,c):v['date']=pd.to_datetime(v.time//86400000,unit='D')
        a=valid(a)
        self.so,self.sc,self.sq=[S(d,k) for k in ('o','c','quote')]
        self.fo,self.fc,self.fq=[F(a,k) for k in ('o','c','quote')]
        c=c.merge(a[['date','symbol','o']],on=['date','symbol'],how='left')
        missing=c.mark.isna()|(c.mark<=0)
        amt=c.rate*c.mark.where(~missing,c.o);zero=(c.time%86400000<3600000)
        c['early']=amt.where(zero,0);c['late']=amt.where(~zero,0);c['fallback']=missing.astype(int)
        sums=c.groupby(['date','symbol'],as_index=False)[['rate','early','late','fallback']].sum()
        self.fr=F(sums,'rate');self.fallback=F(sums,'fallback')
        self.missingmarks=int((F(b,'c').isna()&(self.fo>0)).values.sum())
        for k,key in enumerate(['o','c','quote','l','h']):
            ss=S(d,key);ff=F(a,key)
            if k in (1,3,4):ff=F(b,key).fillna(ff).where(self.fo>0)
            if k==2:
                ss=ss.rolling(30,min_periods=15).median().clip(upper=ss,axis=None).shift()
                ff=ff.rolling(30,min_periods=15).median().clip(upper=ff,axis=None).shift()
            self.buf[k,:,:self.s]=ss.fillna(0);self.buf[k,:,self.s:]=ff.fillna(0)
        for k,key in [(5,'early'),(6,'late')]:self.buf[k,:,self.s:]=F(sums,key).fillna(0)
        assert np.isfinite(self.buf).all()
        self.names='nav spot perp_long perp_short fee funding fills skips limited damage adverse liquidated turnover decision state retries target'.split()
        print('Bybit',self.s,'spot',len(p),'perps',len(a),'prices',len(c),'funding',missing.sum(),'fallback',self.missingmarks,'mark holes',flush=True)

def perp_gate(m):
    p=m.fc;q=m.fq
    med=q.rolling(30).median()
    ok=(p.rolling(90).count()==90)&(med>=5.e6)&(q>=1.25e6)&(m.fr.rolling(7).count()==7)
    size=(m.rules[m.s:,0]<=12.)&(m.fc.values*m.rules[m.s:,1]<=12.)
    return med.where(ok),pd.DataFrame(size,index=p.index,columns=p.columns)
def orderflow(m):
    p=m.fc;q=m.fq
    t,quote=index_frame('flow.csv.gz',['taker','quote'],m.idx,p.columns)
    np.testing.assert_allclose(quote.where(p.notna()).values,q.values,rtol=1.e-7,atol=1.e-7)
    cv=flow(t.where((t>=0)&(t<=q+1.e-6)),q,14)
    sq,st=index_frame('spot/agg.csv.gz',['quote','taker'],m.idx,p.columns)
    return cv,flow(st.where((st<=sq+1.e-6)&(st>=0)),sq,14)
def spot_gate(m):
    c=m.sc;q=m.sq;liq=q.rolling(30).median()
    return liq.where((c.rolling(90).count()==90)&(liq>=2.e6)&(q>=5.e5))
def low(m,liq):
    # Rebuild the fifth-round low-vol model without requiring any Bybit spot taker data.
    c=m.sc;r=c.pct_change(fill_method=None)
    vol=r.rolling(21).std().clip(lower=.009)
    top=liq.rank(axis=1,ascending=False,method='first')<=40
    breadth=((c>c.rolling(50).mean())&top).sum(axis=1)/top.sum(axis=1).clip(lower=1)
    gate=((c.BTC>c.BTC.rolling(100).mean())&(breadth>=.50)).to_numpy()
    values=(-vol).where(top).values
    ids=np.argsort(-values,axis=1,kind='stable')[:,:3]
    w=np.ones(ids.shape)/3
    w[~np.isfinite(col(values,ids)).all(axis=1)]=0.
    i,w=net((ids,w),7,m.n)
    z=np.zeros((m.t,21))
    for j in range(21):z[j:,j]=(np.nan_to_num(col(r.values[:m.t-j],i[j:]))*w[j:]).sum(axis=1)
    scale=np.minimum(1.,.25/np.maximum(np.std(z,axis=1,ddof=1)*np.sqrt(365),.12))
    w*=scale[:,None]
    market=pd.DataFrame(dict(btc100=c.BTC>c.BTC.rolling(100).mean(),breadth=breadth,vol=vol.BTC,crash=c.BTC/c.BTC.shift(3)-1<-.10),index=m.idx)
    return (i,np.ascontiguousarray(w*gate[:,None])),gate,top.sum(axis=1),market
def align(df,target):return df.reindex(columns=target.columns)
def mapplan(plan,b,x):
    i,w=plan
    code={t:k for k,t in enumerate(x.symbol)}
    mapping=np.array([code.get(t,-1) for t in b.symbol]+[-1],dtype='i')
    ids=mapping[i]
    assert ((ids>=0)|(w==0.)).all()
    assert np.array_equal(np.array(x.symbol)[ids[w!=0]],np.array(b.symbol)[i[w!=0]])
    return np.ascontiguousarray(ids),w

def make(m,liq,allowed,cv,st,spot_liq,tag,diagnostics):
    p=m.fc
    basis=p/m.sc.reindex_like(p)-1.
    # Previous Binance-only control keeps its exact original basis definition.
    if tag.startswith('local'):basis=basis.where(basis.abs()<=.10)
    d=dict(f14=cv.values,spot=st.values,basis=basis.values,vol=p.pct_change(fill_method=None).rolling(21).std().values)
    data={'regular':liq.values},allowed.values,d
    u=Universe(m,data,'top36')
    lo,gate,top,market=low(m,spot_liq)
    start=m.idx.get_loc(PERIOD[0])-2
    stop=m.idx.get_loc(min(m.idx[-1],pd.Timestamp(PERIOD[1])))-1
    sl=slice(start,stop)
    eligible=(u.ok&np.isfinite(u.d['f14']))
    good=eligible[sl]
    assert len(good)==len(top[sl]) and (m.idx[-1]<pd.Timestamp(PERIOD[1]) or len(good)==725)
    diagnostics.append(dict(sample=tag,days=len(good),min_perps=good.sum(1).min(),mean_perps=good.sum(1).mean(),
        unique_perps=len(np.unique(u.ids[sl][good])),min_spot=top[sl].min(),mean_spot=top[sl].mean(),gate_days=gate[sl].sum(),
        spot_flow_share=np.isfinite(u.d['spot'][sl][good]).mean(),basis_share=np.isfinite(u.d['basis'][sl][good]).mean()))
    plans=target_plans(m,data,[lo],market,extended=False)
    for name,p in [('flow',Plan()),('flow10',Plan(limit=.10)),('mix',Plan(long='spotMix')),('mix10',Plan(long='spotMix',limit=.10))]:
        leg=u.plan(p)
        plans[name+'_ls']=leg
        for kind,budget in [('6040',np.full(m.t,.4)),('ref',.40*gate)]:
            plan=combine(m,[leg,lo],np.column_stack([1.-budget,budget]))
            key=name+'_'+kind
            if key in plans:
                i,v=plans[key]
                assert np.array_equal(i,plan[0]) and np.allclose(v,plan[1],rtol=0.,atol=1.e-10)
            plans[key]=plan
    score=weak_order(m,u)
    for key,p in [("flow",Plan()),("mix",Plan(long="spotMix"))]:
        plans[key+"_fast"]=book(m,u,score,u.plan(p),lo,1.-.4*gate,.40*gate,buffer=False)
    assert len(plans)==18
    return plans

def select(b,x,builder=make):
    pb,bsize=perp_gate(b)
    px,xsize=perp_gate(x)
    sb,sx=spot_gate(b),spot_gate(x)
    bf,bs=orderflow(b)
    xf,xs=align(bf,x.fc),align(bs,x.fc)
    match=(x.fc/align(b.fc,x.fc)-1).abs()<=.10
    paired=px.notna() & xsize & match & xf.notna()
    same_spot=align(sx,b.sc).notna() & (align(x.sc,b.sc)/b.sc-1).abs().le(.10)
    diag=[]
    modules={'reference':(b,builder(b,pb,bsize,bf,bs,sb,'reference',diag))}
    for label,mask in [('240',x.original),('492',np.ones(len(x.original),dtype=bool))]:
        pair=paired & mask[None,:]
        p0=pb.where(align(pair,b.fc).eq(True))
        key='pair_bn_'+label
        house=builder(b,p0,bsize,bf,bs,sb.where(same_spot),key,diag)
        modules[key]=(b,house)
        modules['pair_by_'+label]=(x,{k:mapplan(y,b,x) for k,y in house.items()})
        local='local_'+label
        modules[local]=(x,builder(x,px.where(match & xf.notna() & mask[None,:]),xsize,xf,xs,sx,local,diag))
    return modules,pd.DataFrame(diag)

def annual(m,pl,z,cap,meta,output):
    if z['ruin']:return
    s,y,j=m.run(pl,1,PERIOD,cap=cap,detail=True)
    assert abs(z['final']-s['final'])<1.e-6
    info,coins,legs=replay(m,cap,y,j)
    prev=cap
    for year,r in y.groupby(y.index.year):
        nav=np.r_[prev,r.nav.values]
        output.append(dict(**meta,year=year,start=prev,end=nav[-1],ret=nav[-1]/prev-1.,
                           dd=(1-nav/np.maximum.accumulate(nav)).max(),**legs.loc[r.index].sum().to_dict()))
        prev=nav[-1]
    return {k:info[k] for k in ['max_error','min_jump','hit500','hit1131','max_short','top_symbol','top_total','funding_symbol','top_funding']}

def main():
    b=Exchange('union')
    x=Bybit(b.idx)
    print('Bybit cross-listings',b.fc.columns.intersection(x.fc.columns).size,flush=True)
    modules,diag=select(b,x)
    print(diag.round(4).to_string(index=False),flush=True)
    assert x.fc.notna().any().sum()==492
    rows=[];risk=[];parts=[]
    cases={'normal':{},'double':dict(mult=2.),'delay':dict(lag=3),'both':dict(mult=2.,lag=3),'noFund':{}}
    for venue,(m,plans) in modules.items():
        for case,extra in cases.items():
            if case=='noFund':
                save=m.buf[5:].copy()
                m.buf[5:]=0.
            for k,pl in plans.items():
                for cap in CAPITAL:
                    meta=dict(venue=venue,rule=k,cap=cap)
                    stats=m.run(pl,1,PERIOD,cap=cap,**extra)
                    rows.append(dict(**meta,case=case,**stats))
                    if case=='normal':
                        chk=annual(m,pl,stats,cap,meta,parts)
                        if chk:risk.append(dict(**meta,**chk))
            if case=='noFund':m.buf[5:]=save
        print('finished',venue,flush=True)
    res=pd.DataFrame(rows)
    assert len(res)==7*18*3*5
    control=res.query("venue=='reference' and case=='normal' and cap==100").set_index('rule')
    for k,target in [('flow_ls',252.94161722575336),('flow_ref',268.0742),('mix10_ref',222.9645)]:
        assert abs(control.at[k,'final']-target)<1.e-4
    a=pd.DataFrame(parts);r=pd.DataFrame(risk)
    np.testing.assert_allclose(a.end-a.start,a.spot+a.long+a.short-a.allfees,atol=1.e-6)
    assert r.max_error.max()<1.e-6
    keep=res[res.case=='normal']
    for k,tab in dict(coverage=diag,results=res,annual=a,risk=r).items():tab.to_csv(HERE/(k+'.csv'),index=False)
    cross=keep.pivot(index=['rule','cap'],columns='venue',values='cagr')
    for label in ('240','492'):
        cross['execution_'+label]=cross['pair_by_'+label]-cross['pair_bn_'+label]
        cross['localized_'+label]=cross['local_'+label]-cross['pair_by_'+label]
    cross.to_csv(HERE/'comparison.csv')
    print(cross.query('cap==100').round(4).to_string(),flush=True)
if __name__=='__main__':main()
