"""Reconcile rounds 5 and 6 at the individual funding debit/credit level and stress positive credits.
Offline only. Pass the frozen root with engine/, inputs/ and results/ as the first argument.
Output is written alongside this file. No code in the original engine is edited.
"""
import os,sys, tempfile, subprocess
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
BASE=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parents[1]
sys.path.insert(0,str(BASE/'engine'))
import core
from evaluate import CAPS,TEST,WINDOWS,Exchange,common,Universe,spot_model,signals,alloc,specs,replace,combine
import numpy as np,pandas as pd
SOURCES=('data','extra','third','fourth','fresh')
def read(src,fields):
    allrows=[]
    for i,group in enumerate(SOURCES):
        f=pd.read_csv(BASE/'inputs'/group/(src+'.csv.gz'),usecols=fields,keep_default_na=False,na_values=[''])
        if i:f=f[~f.symbol.isin(('BTC','ETH'))]
        allrows.append(f)
    return pd.concat(allrows,ignore_index=True)
def matrix(m):
    mark=read('markPriceKlines',['symbol','time','o'])
    mark['date']=pd.to_datetime(mark.time//86400000,unit='D')
    mark=mark.pivot(index='date',columns='symbol',values='o').reindex_like(m.fo)
    f=read('fundingRate',['symbol','time','rate','mark'])
    # Seconds before current settlement since same contract's previous one. No next times used.
    f.sort_values(['symbol','time'],inplace=True)
    hours=f.groupby('symbol').time.diff().div(3600000).round().fillna(8).clip(1,8).values
    day=f.time.values//86400000-m.idx[0].value//86400000000000
    j=pd.Index(m.fc.columns).get_indexer(f.symbol)
    assert (j>=0).all() and (day>=0).all() and (day<m.t).all()
    late=(f.time.values%86400000>=3600000)
    opening=m.fo.values[day,j];keep=np.isfinite(opening)
    miss=~np.isfinite(f.mark.values)|(f.mark.values<=0)
    rate=f.rate.values;price=np.where(miss,opening,f.mark.values)
    ix=(late*m.t+day)*len(m.fc.columns)+j
    def aggregate(v):
        return np.bincount(ix[keep],weights=v[keep],minlength=2*m.t*len(m.fc.columns)).reshape(2,m.t,len(m.fc.columns))
    total=aggregate(rate*price)
    np.testing.assert_allclose(total,np.where(m.fo.notna().values[None,:,:],m.buf[5:7,:,m.s:],0.),rtol=1.e-12,atol=1.e-9)
    def side(g):
        # layer 1 (2 matrices): long pays positive rates. Layer 2: short pays negative rates.
        payer=aggregate(np.maximum(rate,0.)*price)
        earn=aggregate(np.minimum(rate,0.)*price)
        if g=='gross':return np.concatenate([earn,payer])
        if g=='due':return np.concatenate([payer,earn])
        if g=='fallback_worst':
            hi=m.buf[4,day,m.s+j];lo=m.buf[3,day,m.s+j]
            lv=np.where(miss,np.where(rate>0,hi,lo),price)
            sv=np.where(miss,np.where(rate<0,hi,lo),price)
            return np.concatenate([aggregate(lv*rate),aggregate(sv*rate)])
        if g=='debit_only':limit=0.
        elif g=='half_credit':limit=.50
        elif g=='no_unknown_credit':limit=(~miss).astype(float)
        elif g=='cap_10bp_per_settlement':limit=np.minimum(1.,.001/np.maximum(np.abs(rate),1.e-16))
        elif g=='cap_10bp_per_8h':limit=np.minimum(1.,hours*.001/8/np.maximum(np.abs(rate),1.e-16))
        elif g=='cap_50bp_per_8h':limit=np.minimum(1.,hours*.005/8/np.maximum(np.abs(rate),1.e-16))
        elif g=='no_midnight_credit':limit=late.astype(float)
        elif g=='remove_credit_above_10bp':limit=(np.abs(rate)<=.001).astype(float)
        elif g=='remove_credit_above_50bp':limit=(np.abs(rate)<=.005).astype(float)
        elif g=='intact':limit=1.
        else:raise KeyError(g)
        return np.concatenate([payer+aggregate(np.minimum(rate,0.)*price*limit),
                               earn+aggregate(np.maximum(rate,0.)*price*limit)])
    return side,mark,dict(total=len(f),valid=keep.sum(),miss=miss[keep].sum(),gap_mark=(mark.isna()&m.fo.notna()).sum().sum(),active=m.fo.notna().sum().sum(),raw_max=np.max(abs(rate)))
def extension(m):
    # Positive credit shocks differ by position sign. Do not haircut a payment due.
    original=Path(core.ROOT)
    code=(original/'sim.cpp').read_text()
    for k in (5,6):
        x='px(%d,j)'%k
        assert code.count(x)==1
        code=code.replace(x,'px(q[j]<0?%d:%d,j)'%(k+2,k))
    with tempfile.TemporaryDirectory() as d:
        try:
            core.ROOT=Path(d)
            (core.ROOT/'sim.cpp').write_text(code)
            eng,_=core.lib()
        finally:core.ROOT=original
    m.buf=np.concatenate([m.buf,m.buf[5:7]],axis=0)
    return eng
def pf(m):
    d=common(m);u=Universe(m,d,'top36');sp,market=spot_model(m)
    a,_=alloc(signals(m,u,market));budget=a['broadOnly']
    s=specs();ps={'of14':s['baseline'],'mix10':s['winner'],'mix14':replace(s['winner'],limit=.14)}
    plans={}
    for name,p in ps.items():
        leg=u.plan(p)
        plans[name]=leg
        plans[name+'_broadOnly']=combine(m,[leg]+sp,budget)
    from round6 import target_plans,MAIN
    new=target_plans(m,d,sp,market,extended=True)
    plans.update({k:new[k] for k in (*MAIN,'flow_fast','mix_fast')})
    from mapping import aliases
    revised,_=aliases(m,d)
    mapped=target_plans(m,revised,sp,market,extended=True)
    for k in ('mix_cap','mix_spread','mix_fast','mix_ref','mix10_ref'):plans[k+'_unit']=mapped[k]
    return plans
def detail(m,mark,terms,pl,fields):
    name,period,cap=fields.values()
    z,y,j=m.run(pl,1,WINDOWS[period],cap=cap,detail=True)
    assert not z['ruin']
    assert (j.loc[j.kind==1,'time']-j.loc[j.kind==1,'signal']).dt.days.eq(2).all()
    names=j.symbol.unique().tolist()
    ids=np.array([m.symbol.index(t) for t in names])
    start=m.idx.get_loc(y.index[0]);drop=slice(start,start+len(y))
    def pivot(x):return x.groupby([j.time,j.symbol]).sum().unstack().reindex(index=y.index,columns=names).fillna(0.).values
    q=pivot(j.units).cumsum(axis=0)
    q[abs(q)<m.rules[ids,1][None,:]*.0001]=0.
    prev=np.vstack([np.zeros((1,q.shape[1])),q[:-1]])
    ix=ids>=m.s;perp=ids[ix]-m.s
    q1=q[:,ix];q0=prev[:,ix]
    def px(k):return m.buf[k,drop][:,ids]
    def fund(key):
        a,b,c,d=terms[key][:,drop][:,:,perp]
        return (-q0*np.where(q0>=0,a,c),-q1*np.where(q1>=0,b,d))
    c0,c1=fund('gross');h0,h1=fund('due')
    credits=c0+c1;debits=h0+h1
    assert c0.min()>=-1.e-7 and c1.min()>=-1.e-7 and h0.max()<=1.e-7 and h1.max()<=1.e-7
    np.testing.assert_allclose((credits+debits).sum(axis=1),y.funding,atol=1.e-6)
    opening=px(0);price=px(1);open_f=opening[:,ix]
    open_mark=mark.values[drop][:,perp]
    open_mark=np.where(np.isfinite(open_mark)&(open_f>0),open_mark,open_f)
    q0eff=q0*(open_f>0)
    prior=np.r_[cap,y.nav.values[:-1]]
    # Account cash is the synthetic notional cash from the engine. Unavailable holdings already exited.
    cash=y.nav.values-(price*q).sum(axis=1)
    post_trade=cash-(c1+h1).sum(axis=1)
    pre_trade=post_trade+pivot((j.price*j.units+j.cost).where(j.kind==1,0.)).sum(axis=1)
    def room(cashlike,qty,mp):
        val=qty*mp
        return cashlike+val.sum(axis=1)-.05*abs(val).sum(axis=1)
    pre0=room(pre_trade,q0eff,open_mark)
    pre1=room(post_trade,q1,open_mark)
    open_equity=post_trade+(q*opening).sum(axis=1)
    gross=abs(q*opening).sum(axis=1)
    # Tighten daily test by charging ALL remaining funding debits before trough, crediting nothing yet.
    adverse=q1*np.where(q1>=0,px(3)[:,ix],px(4)[:,ix])
    margin=cash+adverse.sum(axis=1)-.05*abs(adverse).sum(axis=1)
    margin_strict=margin-c1.sum(axis=1)
    np.testing.assert_allclose(cash+adverse.sum(axis=1)+(q[:,~ix]*px(3)[:,~ix]).sum(axis=1),y.adverse,atol=1.e-6)
    gap=np.abs(open_mark/np.maximum(open_f,1.e-10)-1)
    gap=np.where((q0eff!=0)|(q1!=0),gap,0.)
    maxgap=np.unravel_index(gap.argmax(),gap.shape)
    fc=pivot((j.price*j.units).abs().where(j.kind==1,0.))[:,ix]
    ratio=np.nan_to_num(fc/np.maximum(1,m.fq.values[drop][:,perp]))
    i,jj=np.unravel_index(ratio.argmax(),ratio.shape)
    overlap=0
    for v,n in enumerate(np.array(names)[ix]):
        ss='s.'+n[2:]
        if ss in names:
            overlap+=np.count_nonzero((q1[:,v]<0)&(q[:,names.index(ss)]>0))
    def w(x):return float((x.sum(axis=1)/prior).sum()/len(y)*365)
    v10=sum(fund('remove_credit_above_10bp'))
    v50=sum(fund('remove_credit_above_50bp'))
    vmiss=sum(fund('no_unknown_credit'))
    fund_t=credits+debits
    result=dict(**fields,cagr=z['cagr'],dd=z['dd'],net_funding=y.funding.sum(),credits=credits.sum(),debits=debits.sum(),
        above10=(fund_t-v10).sum(),above50=(fund_t-v50).sum(),unknown=(fund_t-vmiss).sum(),
        annualized_credit=w(credits),annualized_debit=w(debits),annualized_above10=w(fund_t-v10),annualized_above50=w(fund_t-v50),
        best_day_credit=(credits.sum(axis=1)/prior).max(),best_credit_date=str(y.index[(credits.sum(axis=1)/prior).argmax()].date()),
        long_credit=(np.where(q0eff>0,c0,0.)+np.where(q1>0,c1,0.)).sum(),short_credit=(np.where(q0eff<0,c0,0.)+np.where(q1<0,c1,0.)).sum(),
        early_credit=c0.sum(),post_credit=c1.sum(),max_unreceived=(c1.sum(axis=1)/prior).max(),
        pre_margin=(pre0/prior).min(),post_margin=(pre1/prior).min(),
        pre_cross=(pre0<=0).sum(),post_cross=(pre1<=0).sum(),worst_margin=(margin/prior).min(),tight_margin=(margin_strict/prior).min(),
        tight_cross=(margin_strict<=0).sum(),tight_date=str(y.index[(margin_strict/prior).argmin()].date()),
        largest_mark_open_gap=gap.max(),gap_symbol=np.array(names)[ix][maxgap[1]],gap_date=str(y.index[maxgap[0]].date()),
        forced=(j.kind==2).sum(),forced_perp=((j.kind==2)&j.symbol.str.startswith('p.')).sum(),
        open_gross_peak=(gross/open_equity).max(),open_over100=(gross>open_equity+1.e-6).sum(),
        spot_and_short_days=overlap,abs_max_day_part=ratio[i,jj],max_part_coin=np.array(names)[ix][jj],max_part_date=str(y.index[i].date()))
    attrib=pd.DataFrame(dict(**fields,symbol=np.array(names)[ix],net=fund_t.sum(axis=0),credit=credits.sum(axis=0),above10=(fund_t-v10).sum(axis=0),above50=(fund_t-v50).sum(axis=0)))
    return result,attrib
def study():
    m=Exchange('union')
    plans=pf(m)
    side,mark,stats=matrix(m)
    print('MARKETS',stats,flush=True)
    terms={n:side(n) for n in ('gross','due','no_unknown_credit','remove_credit_above_10bp','remove_credit_above_50bp')}
    rows=[];coins=[];tests=[]
    for name,pl in plans.items():
        for period in TEST:
            for cap in CAPS:
                r,a=detail(m,mark,terms,pl,dict(name=name,period=period,cap=cap))
                rows.append(r);coins.append(a)
    d=pd.DataFrame(rows);d.to_csv(HERE/'margins.csv',index=False)
    pd.concat(coins).to_csv(HERE/'income.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    ref=d.set_index(['name','period','cap'])
    print('MARGINS',len(d),flush=True)
    print('Pressure and funding receipts checked',flush=True)
    saved=core.engine
    original=m.buf
    try:
        core.engine=extension(m)
        for tag in ('intact','no_unknown_credit','fallback_worst','half_credit','debit_only','no_midnight_credit','cap_10bp_per_settlement','cap_10bp_per_8h','cap_50bp_per_8h','remove_credit_above_10bp','remove_credit_above_50bp'):
            m.buf[5:9,:,m.s:]=terms[tag] if tag in terms else side(tag)
            for name,pl in plans.items():
                for period in TEST:
                    for cap in CAPS:
                        z=m.run(pl,1,WINDOWS[period],cap=cap)
                        if tag=='intact':np.testing.assert_allclose(z['cagr'],ref.loc[(name,period,cap),'cagr'],atol=1.e-10)
                        tests.append(dict(name=name,period=period,cap=cap,case=tag,**z))
            print(tag,flush=True)
    finally:
        core.engine=saved
        m.buf=original
    v=pd.DataFrame(tests)
    v.to_csv(HERE/'funding_cases.csv',index=False)
    print(v.query("cap==100").pivot(index=['name','period'],columns='case',values='cagr').round(3).to_string())
if __name__=='__main__':study()
