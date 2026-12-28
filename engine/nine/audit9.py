"""Audit fills, independent cash, short squeezes and concentration of actual gains."""
from lab9 import *
from accounts9 import product,cases,audit_case,checked_delay,TESTS,MAIN_FUNDS,EXPANDED
from ledger8 import prepare,audit
from margin8 import margin
from attribution8 import decompose
from tape9 import hours,bounds


def calculate_roots(m,h,y):
    # Re-listings are not traded as a continuation. Combine them for risk reporting.
    names,roots=np.unique(m.root_codes[h.j-m.s],return_inverse=True)
    t=h.t
    ret=h.nav/h.prev-1.
    annual=365./len(y)
    scale=np.divide(np.log1p(ret),ret,out=np.ones_like(ret),where=ret!=0.)/h.prev
    f=scale[t]*annual
    def amount(v):
        return np.bincount(roots,weights=v,minlength=len(names))
    coins=pd.DataFrame(dict(symbol=names,days=amount(h.post!=0).astype(int),
           long_days=amount(h.post>0).astype(int),short_days=amount(h.post<0).astype(int),
           net=amount(h.net),price=amount(h.value),income=amount(h.income),fee=amount(h.fee+h.damage),
           log_net=amount(h.net*f),log_price_after=amount((h.value-h.fee-h.damage)*f),
           log_income=amount(h.income*f),log_ext_credit=amount(h.ext_credit*f),
           log_long=amount((h.long+h.long_fund-h.long_cost)*f),
           log_short=amount((h.short+h.short_fund-h.short_cost)*f)))
    coins=coins.sort_values(['log_net','symbol'],ascending=[False,True]).reset_index(drop=True)
    coins['rank']=np.arange(1,len(coins)+1)
    compare(coins.log_net.sum(),np.log(h.nav[-1]/CAP)*annual,'root totals')
    compare(coins.log_net,coins.log_price_after+coins.log_income,'root price and payments')
    positive=coins.log_net.clip(lower=0.).sum()
    assert positive>0.
    net=coins.log_net.sum()
    top=coins.iloc[0]
    def portion(v):
        return v/net if net>0. else np.nan
    summary=dict(roots=len(coins),leader=top.symbol,leader_value=top.log_net,
                 leader_positive=top.log_net/positive,leader_net=portion(top.log_net),
                 leader_price=top.log_price_after,leader_rates=top.log_income,
                 four_positive=coins.log_net[:4].sum()/positive,
                 four_net=portion(coins.log_net[:4].sum()),leaders='|'.join(coins.symbol[:4]),
                 root_hhi=((coins.log_net.clip(lower=0.)/positive)**2).sum(),
                 alarm=bool(top.log_net/positive>.25 or portion(top.log_net)>.5))
    ev=h.ev
    delta=ev.amount/h.prev[t[ev.cell]]
    peak=np.argmax(delta)
    low=np.argmin(delta)
    for k,i in [('largest_credit',peak),('largest_debit',low)]:
        summary[k]=delta[i]
        summary[k+'_symbol']=names[roots[ev.cell[i]]]
        summary[k+'_date']=y.index[t[ev.cell[i]]].date()
        summary[k+'_hour']=ev.hour[i]
        summary[k+'_cash']=ev.amount[i]
    annual_rows=[]
    for yr in np.unique(y.index.year):
        keep=np.asarray(y.index.year==yr)
        days=keep.sum()
        v=amount(h.net*scale[t]*keep[t])
        z=v.argmax()
        event=keep[t]
        wins=np.maximum(v,0.).sum()
        w=h.net*scale[t]
        lead=np.flatnonzero(event)[w[event].argmax()]
        lost=np.flatnonzero(event)[w[event].argmin()]
        annual_rows.append(dict(year=yr,days=days,realized=np.expm1(v.sum()),
            drawdown=drawdown(1.+ret[keep]),leader=names[z],sum_positive=wins,
            contribution=v[z],share=v[z]/wins if wins else np.nan,
            ratio=v[z]/v.sum() if v.sum()>0. else np.nan,
            largest_day=names[roots[lead]],largest_pnl=w[lead],
            worst_day=names[roots[lost]],worst_pnl=w[lost],
            log_fund=(h.income*scale[t])[event].sum(),log_fee=(h.fee*scale[t])[event].sum(),
            log_price_after=((h.value-h.fee-h.damage)*scale[t])[event].sum()))
    compare(np.prod([1.+v['realized'] for v in annual_rows]),h.nav[-1]/CAP,'calendar returns')
    return coins,summary,annual_rows


def drawdown(growth):
    nav=np.r_[1.,np.cumprod(growth)]
    return (1.-nav/np.maximum.accumulate(nav)).max()


def envelope(m,raw):
    """Widen conflicts conservatively using independently archived 1-minute bars."""
    keys,lo,hi=raw
    extra=csv(IN/'envelope.csv.gz')
    t=m.idx.get_indexer(pd.to_datetime(extra.date))
    j=m.fc.columns.get_indexer(extra.symbol)+m.s
    second=m.fc.columns.get_indexer(extra.symbol+'@')+m.s
    use=(j<m.s)|(m.buf[0,t,j]<=0)
    j[use]=second[use]
    assert (t>=0).all() and (j>=m.s).all() and (m.buf[0,t,j]>0).all()
    ix=np.searchsorted(keys,t*m.n+j)
    assert np.array_equal(keys[ix],t*m.n+j)
    h=extra.hour.to_numpy()
    a=lo[ix,h].copy()
    b=hi[ix,h].copy()
    lo[ix,h]=np.minimum(extra.low,a)
    hi[ix,h]=np.maximum(extra.high,b)
    changed=(lo[ix,h]<a*.999)|(hi[ix,h]>b*1.001)
    write('envelope_changes.csv',extra.assign(original_low=a,original_high=b)[changed])
    print('minute envelope',len(extra),'changes over 10bp',changed.sum(),flush=True)
    return keys,lo,hi


def main():
    m,r,pools,plans=load_locked()
    later=checked_delay(r,plans)
    tape=hours(m)
    prepare(m)
    marks=envelope(m,bounds(m))
    risks=[];paths=[];attrib=[];legs=[];events=[];annual=[];levels=[];checks=[]
    prior=csv(OUT/'accounts.csv.gz').query('path=="hourly"').set_index(['fund','test','name','period'])
    for fund,path,test,periods,names in cases():
        if path!='hourly' or not any(audit_case(fund,test,x,'whole') for x in names):
            continue
        conf=TESTS[test]
        target=later if 'lag' in conf else plans
        with scenario(m,tape,fund):
            for name,period in product(names,periods):
                if not audit_case(fund,test,name,period):
                    continue
                tag=dict(name=name,period=period,fund=fund,test=test)
                s,y,j=run(m,target,name,period,CAP,mode='full',tape=tape,gate=False,**conf)
                ref=prior.loc[fund,test,name,period]
                for field in ('final','cagr','dd','net_funding','cost','trades','miss','ruin'):
                    compare(s[field],ref[field],field)
                if s['ruin']:
                    risks.append(dict(**tag,ruin=True))
                    continue
                h=audit(m,target[name],CAP,y,j,tape,fund,gate=False,**conf)
                checks.append(dict(**tag,**h.info))
                keep=test=='ordinary' and fund=='base' and name in EXPANDED and period in ('whole','late')
                v,f=margin(m,h,CAP,y,marks,capture=keep)
                risks.append(dict(**tag,ruin=False,**v))
                if keep:
                    paths.append(f.assign(**tag))
                if test!='ordinary':
                    continue
                info,_,band,_,_=decompose(m,y,h,tag)
                coins,summary,yr=calculate_roots(m,h,y)
                attrib.append(dict(**info,**summary))
                levels.extend(band)
                if fund=='base':
                    legs.append(coins.assign(**tag))
                    if period=='whole':
                        annual.extend(dict(**a,**tag) for a in yr)
                if keep:
                    ev=h.ev
                    key=np.argsort(ev.amount/h.prev[h.t[ev.cell]],kind='stable')
                    q=np.unique(np.r_[key[:25],key[-25:]])
                    events.append(pd.DataFrame(dict(date=y.index[h.t[ev.cell[q]]],hour=ev.hour[q],
                          symbol=np.array(m.symbol)[h.j[ev.cell[q]]],units=ev.units[q],rate=ev.rate[q],
                          price=ev.px[q],interval=m.length[ev.src[q]],estimate=ev.estimated[q],
                          amount=ev.amount[q],per_equity=ev.amount[q]/h.prev[h.t[ev.cell[q]]])).assign(**tag))
        print('audited',fund,test,len(risks),'gaps',sum(v.get('uncovered',0) for v in risks),flush=True)
    risk=pd.DataFrame(risks)
    assert not risk.duplicated(['name','period','fund','test']).any()
    assert risk.uncovered.sum()==0
    write('risk.csv.gz',risk)
    write('execution.csv.gz',checks)
    write('margin_paths.csv.gz',pd.concat(paths,ignore_index=True))
    write('attribution.csv.gz',attrib)
    write('by_asset.csv.gz',pd.concat(legs,ignore_index=True))
    write('by_year.csv',annual)
    write('fee_bands.csv.gz',levels)
    write('large_payments.csv.gz',pd.concat(events,ignore_index=True))


if __name__=='__main__':
    main()
