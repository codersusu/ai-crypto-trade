"""Reprice each account and restart from cash. Calendar blocking never changes the orders."""
from engine11 import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import sys

FAMILY=[c.name for c in CASES if c.family!='phase']
DETAILED=['C','E','cash80',*PRIMARY,'early_L','earlyNow_L','fade_S','outside_L','outside_S','outside_B',
          'fast1_B','fast1_L','fast1_S','fast24_B','slow1_B','mix_fast1_B_slots','mix_outside_B_slots']
def safe_ratio(x,y):return x/y if y else np.nan
def qstats(r,keep=False):
    a=r.y
    nav=r.series('nav')
    prev=np.r_[CAP,nav[:-1]]
    days=len(nav);k=365./days
    dd=1.-nav/np.maximum.accumulate(np.r_[CAP,nav])[1:]
    change=nav/prev-1.
    net=np.log(nav[-1]/CAP)*k
    assert np.isfinite(nav).all() and nav.min()>0.
    totals=dict(zip(S,a.sum(0)))
    price=(r.series('lp')+r.series('sp'))-r.series('fees')-r.series('damage')
    inc=r.series('income')
    assert abs(price.sum()+inc.sum()-(nav[-1]-CAP))<1e-5
    turnover=r.series('turn')
    logf=np.divide(np.log1p(change),change,out=np.ones_like(change),where=change!=0.)/prev*k
    turn=(turnover/prev).sum()*k
    basic=dict(days=days,final=nav[-1],cagr=np.expm1(net),dd=dd.max(),hourdd=r.series('barclosedd').max(),
        worst=change.min(),gross=(r.series('gross')/nav).mean(),intraday=totals['exposure']/days,
        turnover=turn,partial=totals['breach'],breach10=totals['breach10'],shock=totals['shock'],
        pair=totals['pair'],all_short=totals['all'],outsize=totals['danger'],slack=r.series('minslack').min(),
        jump=r.series('jumplimit').min(),miss=totals['missing'],gaps=totals['boundgap'],stale=totals['stale'],
        max_short=r.series('maxone').max(),peak_gross=r.series('grosspeak').max(),
        hours_over=totals['over'],cost=totals['fees'],fund=inc.sum(),price=price.sum(),
        trades=totals['fills'],forced=totals['forced'],done=totals['done'],requested=totals['want'],
        opt_base=(price*logf).sum(),opt_fund=(inc*logf).sum(),signed=totals['netmean']/days)
    if not keep:return basic
    logcost=(r.series('fees')*logf).sum()
    concentration={}
    if r.asset is not None:
        pnl=r.asset[:,A.index('pnl')]
        value=r.asset[:,A.index('lognet')]
        assert abs(pnl.sum()+CAP-nav[-1])<2.e-6
        assert abs(value.sum()*k-net)<2.e-8
        roots=array_codes
        size=np.bincount(roots,weights=value*k)
        i=size.argmax()
        positive=np.maximum(size,0.).sum()
        concentration=dict(leader=root_names[i] if positive else '',leader_log=size[i],
            leader_net=size[i]/net if net>0 else np.nan,leader_positive=safe_ratio(size[i],positive),
            four_positive=safe_ratio(np.sort(size)[-4:].sum(),positive),symbols=len(np.unique(roots[pnl!=0.])))
    count=totals['exit_count'];seven=totals['day_slots']
    turnover_total=turnover.sum()
    price_gross=price+r.series('fees')
    result=dict(**basic,**concentration,fee_log=logcost,exposure_abs=np.abs(r.series('netmean')).mean(),
          sharpe=np.sqrt(365)*safe_ratio(change.mean(),change.std(ddof=1)),
          calmar=safe_ratio(np.expm1(net),dd.max()),vol=np.sqrt(365)*change.std(ddof=1),
          avg_names=totals['endnames']/days,dd_bottom=int(dd.argmax()),worst_day=int(change.argmin()),
          long_gross=totals['lp'],short_gross=totals['sp'],long_fee=totals['lc'],short_fee=totals['sc'],
          long_fund=totals['lf'],short_fund=totals['sf'],long_net=totals['lp']+totals['lf']-totals['lc'],
          short_net=totals['sp']+totals['sf']-totals['sc'],turn_usdt=turnover_total,damage=totals['damage'],
          receive=totals['positive'],payments=totals['negative'],est=totals['est_credit'],
          unfilled=totals['small'],no_open=totals['noprice'],clipped=totals['clipped'],hour_limit=totals['partial'],
          attempts=totals['attempts'],empty=totals['zero'],complete=totals['filledorders'],
          ratio=safe_ratio(totals['done'],totals['want']),active_days=(turnover>0.).sum(),
          order_events=totals['newlong']+totals['newshort'],volume_bps=1.e4*safe_ratio(totals['fees'],turnover_total),
          even_bps=1.e4*safe_ratio(((price_gross+inc)/prev).sum(),(turnover/prev).sum()),
          even_price_bps=1.e4*safe_ratio((price_gross/prev).sum(),(turnover/prev).sum()),
          weighted_bps=1.e4*safe_ratio((r.series('fees')/prev).sum(),(turnover/prev).sum()),
          stuck=totals['stuck'],stuck_long=totals['stuck_long'],stuck_short=totals['stuck_short'],
          residual_peak=(r.series('residual')/prev).max(),exit_sample=count,exit7_n=seven,
          exit1=totals['exit_one'],exit7=totals['exit_seven'],exit_one_rate=safe_ratio(totals['exit_one'],count),
          exit_seven_rate=safe_ratio(totals['exit_seven'],seven),capped=totals['capped'],disabled=totals['disabled'])
    assert abs(result['long_net']+result['short_net']-(nav[-1]-CAP))<2.e-6
    return result

def by_asset(m,r):
    a=pd.DataFrame(r.asset,columns=A).assign(symbol=m.roots).groupby('symbol',as_index=False).sum()
    a=a[(a.expense>0)|(a.pnl!=0)]
    a.loc[:,[k for k in A if k.startswith('log')]]*=365./len(r.y)
    return a.sort_values(['lognet','symbol'],ascending=[False,True])

def yearly(m,r):
    rows=[]
    nav=r.series('nav')
    prev=np.r_[CAP,nav[:-1]]
    yr=m.date[r.start:r.end+1].year
    for y in yr.unique():
        z=yr==y
        a=np.r_[prev[z][0],nav[z]]
        def total(k):return r.series(k)[z].sum()
        rows.append(dict(year=y,days=z.sum(),start=a[0],end=a[-1],ret=a[-1]/a[0]-1.,
              dd=(1.-a/np.maximum.accumulate(a)).max(),fund=total('income'),cost=total('fees'),
              price=a[-1]-a[0]-total('income'),turn=(r.series('turn')[z]/prev[z]).sum(),
              gross=total('exposure')/z.sum(),pair=total('pair'),broad=total('all'),stuck=total('stuck')))
    return rows

def worker(name):
    c=CASES_BY_ID[name]
    rows=[];assets=[];nav=[];years=[];sample=[];evidence=[];risk=[]
    e=engine;m=e.m
    for period in STAGES:
        start,end=m.span(period)
        req=e.prepare(c,start)
        for test in (TESTS if period in ('whole','late') and name in FAMILY else ['base']):
            base=test=='base';detail=base and period in ('whole','late')
            audit=detail and (name in DETAILED)
            tag=dict(name=name,test=test,period=period)
            r=e.run(c,period,test,attr=detail,trace=audit,request=req)
            info=qstats(r,detail)
            rows.append({**tag,**info})
            if detail:
                if name in FAMILY:
                    nav.append(pd.DataFrame(dict(day=np.arange(start,end+1),nav=r.series('nav'),price=r.series('lp')+
                        r.series('sp')-r.series('fees')-r.series('damage'),fund=r.series('income'),
                        cost=r.series('fees'),gross=r.series('exposure'),signed=r.series('netmean'))).assign(name=name,period=period))
                    assets.append(by_asset(m,r).assign(name=name,period=period))
                    z=r.daily(m)
                    for kind,k in [('tight','minslack'),('squeeze','jumplimit'),('single','maxone'),('residual','residual')]:
                        ix=(z[k].argmin() if kind in ('tight','squeeze') else z[k].argmax())
                        if not np.isfinite(z[k].iloc[ix]):continue
                        risk.append(dict(name=name,period=period,kind=kind,day=ymd(z.date.iloc[ix]),metric=z[k].iloc[ix],
                            nav=z.nav.iloc[ix],symbol=m.symbols[int(z.tight_id.iloc[ix])] if z.tight_id.iloc[ix]>=0 and kind=='tight' else ''))
                if period=='whole':years.extend([{**r0,'name':name} for r0 in yearly(m,r)])
                if audit:
                    if name in PRIMARY+['C','E','outside_B','fast1_B']:
                        evidence.append(pd.DataFrame(r.trades,columns=X).assign(name=name,period=period))
                    sample.append(r.daily(m)[['date','nav','fees','income','damage','turn','gross','long','short','fills',
                        'minslack','jumplimit','shock','danger','pair','all','missing','boundgap','stuck','residual',
                        'exposure','netmean','lp','sp','lf','sf','lc','sc','maxone','grosspeak']].assign(name=name,period=period))
    return rows,assets,nav,years,sample,evidence,risk

def monthly(name):
    c=CASES_BY_ID[name]
    m=engine.m;out=[]
    for a,b in m.restart():
        r=engine.run(c,(a,b),attr=False)
        out.append(dict(name=name,start=ymd(m.date[a]),end=ymd(m.date[b]),**qstats(r)))
    return out

def section(items):
    return [v for part in items for v in part]
def main(restarts=False,workers=3):
    global engine,array_codes,root_names
    engine=load_engine()
    root_names,array_codes=np.unique(engine.m.roots,return_inverse=True)
    ref=refcheck(engine)
    put('anchors.csv',ref)
    items=FAMILY if restarts else [c.name for c in CASES]
    stack=[]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        for i,k in enumerate(pool.map(monthly if restarts else worker,items)):
            if (i+1)%10==0 or i+1==len(items):print('accounts',i+1,'of',len(items),flush=True)
            stack.append(k)
    if restarts:
        put('restarts.csv.gz',section(stack));return
    rows,assets,nav,years,sample,evidence,risk=map(section,zip(*stack))
    print('paths',len(rows),'evidence',sum(map(len,evidence)),flush=True)
    put('accounts.csv.gz',rows)
    put('years.csv',years)
    put('worst.csv',risk)
    for k,data in [('holdings',assets),('nav',nav),('daily',sample),('fills',evidence)]:
        put(k+'.csv.gz',pd.concat(data,ignore_index=True))

if __name__=='__main__':main('--restarts' in sys.argv)
