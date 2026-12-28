"""Separate paired spot/perpetual account. No spot borrow, rebates, collateral value of spot or atomic venue guarantee."""
from suite import *
from fractions import Fraction
from math import gcd,lcm,floor
def common_step(spot_single,perp_contract,scale):
    a=Fraction(str(spot_single))/int(scale)
    b=Fraction(str(perp_contract))
    return float(Fraction(lcm(a.numerator,b.numerator),gcd(a.denominator,b.denominator)))
def candidates(m,r):
    ids,scale,_,b=matches(m)
    valid=(r.liq.notna()&map_spot(m,r.spot).notna()&(b.abs()<=.10))
    top36=r.liq.rank(axis=1,ascending=False,method='first')<=36
    fees=m.fr.rolling(7).mean()
    panels={}
    for name in ['positive','cover_cost','majors']:
        ok=valid.copy()
        if name=='majors':ok.loc[:,~ok.columns.isin(['BTC','ETH'])]=False
        else:ok=ok&top36
        required=2.*(.0018+.0012)/7. if name=='cover_cost' else 0.
        matrix=fees.where(ok&(fees>required)).values
        pred=np.argsort(-matrix,axis=1,kind='stable')[:,:4]
        pred[~np.isfinite(col(matrix,pred))]=-1
        panels[name]=pred
    lots=np.array([common_step(m.rules[s,1],m.rules[m.s+j,1],scale[j]) if s>=0 else np.nan for j,s in enumerate(ids)])
    return panels,(ids,scale,lots)
def charges(amount,is_spot,volume,mult):
    return amount*(.0018 if is_spot else .0012)*mult*(1.+min(1.,45.*np.sqrt(amount/max(1.,volume))))
def replay(m,targets,params,period,cap,lag=2,mult=1.,minimum=5.):
    # Spot units per contract are exactly matched at entry, unchanged until a valid paired exit.
    ids,scale,lots=params
    first,last=[m.idx.get_loc(d) for d in SPANS[period]]
    active={};pending=set()
    cash=cap;fee=funding=0.
    opened=closed=skipped=refused=deferred=forced=0
    nav=[];exposure=[];risk=0;worst=1.;default=0
    entry_price=0.;turn=0.;prev=cap
    px=m.buf;rule=m.rules
    for i in range(first,last+1):
        signal=i-lag
        rebalance=m.idx[signal].weekday()==0
        wants=[j for j in targets[signal] if j>=0]
        if rebalance:pending=set(active)-set(wants)
        # 00:00 cash flows on yesterday's short, exits and then fresh matched entries.
        for j,q in list(active.items()):
            s=ids[j];p=m.s+j;u=scale[j]
            sp=px[0,i,s];pp=px[0,i,p]
            cash+=q*px[7,i,p];funding+=q*px[7,i,p]
            if not sp or not pp:
                # A missing spot is marked to zero. A missing derivative closes at yesterday's mark plus a 5% penalty.
                z=pp or px[1,i-1,p]
                c=charges(q*u*sp,True,px[2,i,s],mult)+(charges(q*pp,False,px[2,i,p],mult) if pp else .05*z*q)
                cash+=q*(u*sp-z)-c;fee+=c;forced+=1
                active.pop(j);pending.discard(j);continue
            if j not in pending:continue
            ss=q*sp*u;ff=q*pp
            if (ss<max(minimum,rule[s,0])-1.e-7 or q*u>rule[s,2]+1.e-7 or q>rule[p,2]+1.e-7 or
                ss>.0002*px[2,i,s]+1.e-7 or ff>.0002*px[2,i,p]+1.e-7):
                deferred+=1;continue
            c=charges(ss,True,px[2,i,s],mult)+charges(ff,False,px[2,i,p],mult)
            cash+=ss-ff-c;fee+=c;closed+=1;turn+=ss+ff
            active.pop(j);pending.remove(j)
        budget=cash+sum(q*(scale[j]*px[0,i,ids[j]]-px[0,i,m.s+j]) for j,q in active.items())
        if rebalance:
            for j in wants:
                if j in active:continue
                if len(active)>=4:refused+=1;continue
                s=ids[j];p=m.s+j;u=scale[j]
                assert s>=0
                sp=px[0,i,s];pp=px[0,i,p]
                if not sp or not pp or not px[2,i,s] or not px[2,i,p]:refused+=1;continue
                gross=sum(q*(scale[h]*px[0,i,ids[h]]+px[0,i,m.s+h]) for h,q in active.items())
                qmax=min(.06*budget/max(sp*u,pp),rule[s,2]/u,rule[p,2],.0002*px[2,i,s]/(sp*u),
                         .0002*px[2,i,p]/pp,max(0.,budget-gross)/(sp*u+pp)/(1.+.0036*mult))
                q=floor(qmax/lots[j]+1.e-8)*lots[j]
                ss=q*sp*u;ff=q*pp
                if ss<max(minimum,rule[s,0])-1.e-7 or ff<max(minimum,rule[p,0])-1.e-7:
                    skipped+=1;continue
                assert abs(q/rule[p,1]-round(q/rule[p,1]))<1.e-4 and abs(q*u/rule[s,1]-round(q*u/rule[s,1]))<1.e-4
                c=charges(ss,True,px[2,i,s],mult)+charges(ff,False,px[2,i,p],mult)
                cash+=ff-ss-c;fee+=c;opened+=1;turn+=ss+ff
                active[j]=q;entry_price+=ff
        sp=locked=extreme=largest=0.
        for j,q in active.items():
            f=q*px[8,i,m.s+j]
            cash+=f;funding+=f
            sp+=q*scale[j]*px[1,i,ids[j]]
            value=q*px[1,i,m.s+j]
            locked+=value;largest=max(largest,value)
            extreme+=q*px[4,i,m.s+j]
        equity=cash+sp-locked
        if largest>0 and cash-1.05*locked<=1.05*largest*5:risk+=1
        worst=min(worst,(cash-1.05*extreme)/max(1.e-8,prev))
        if equity<=0 or (extreme>0 and cash<=1.05*extreme):
            nav.extend([0.]*(last-i+1));default=1;break
        nav.append(equity);exposure.append(locked/equity);prev=equity
    path=np.r_[cap,nav]
    fee_est=0.
    for j,q in active.items():
        s=ids[j];p=m.s+j
        fee_est+=charges(q*scale[j]*px[1,last,s],True,px[2,last,s],mult)+charges(q*px[1,last,p],False,px[2,last,p],mult)
    return dict(final=path[-1],cagr=(path[-1]/cap)**(365./len(nav))-1.,dd=np.max(1.-path/np.maximum.accumulate(path)),
              net_funding=funding,fees=fee,basis=path[-1]-cap-funding+fee if not default else np.nan,
              opened=opened,closed=closed,forced=forced,deferred=deferred,blocked=refused,skipped=skipped,
              ending_pairs=len(active),entry_notional=entry_price,turnover=turn,avg_short=np.mean(exposure) if exposure else 0.,
              min_room=worst,hit500=risk,ruin=default,unwind_estimate=fee_est)
def main():
    m=Book();r=Research(m)
    panels,params=candidates(m,r)
    out=[]
    for test in ('base','half','debit','joint','min10'):
        kw={'joint':dict(lag=3,mult=2.),'min10':dict(minimum=10.)}.get(test,{})
        with m.changes(fund=test if test in ['half','debit'] else 'base'):
            for k,pl in panels.items():
                for cap in CAPS:
                    for period in SAMPLE:
                        out.append(dict(name=k,test=test,period=period,cap=cap,**replay(m,pl,params,period,cap,**kw)))
    export('carry.csv',out)
if __name__=='__main__':main()
