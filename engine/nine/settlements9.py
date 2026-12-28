"""Audit every covered contract-day, price boundary and gap before marked settlements."""
from lab9 import *
from tape9 import bounds,hours
from ledger8 import prepare,audit
from accounts9 import product


def main():
    m,r,pools,plans=load_locked()
    prepare(m)
    keys,lo,hi=bounds(m)
    held=csv(CACHE/'held.csv')
    b=held.code.to_numpy()
    ix=np.searchsorted(keys,b)
    np.testing.assert_array_equal(keys[ix],b)
    t,j=b//m.n,b%m.n
    a=lo[ix].min(1);c=hi[ix].max(1)
    day_low,day_high=m.buf[3,t,j],m.buf[4,t,j]
    ratio_lo=a/day_low-1.
    ratio_hi=c/day_high-1.
    mask=(np.abs(ratio_lo)>.001)|(np.abs(ratio_hi)>.001)
    write('range_flags.csv',held.assign(daily_low=day_low,daily_high=day_high,
                   hourly_low=a,hourly_high=c)[mask])
    # Amounts and intra-hour risk use unmodified direct settlement prices.
    fee_key=m.dates*m.n+m.contracts+m.s
    use=np.isin(fee_key,b)
    sel=np.flatnonzero(use)
    rows=np.searchsorted(keys,fee_key[sel]);hr=m.hours[sel]
    low,high=lo[rows,hr],hi[rows,hr]
    f=m.settle[sel]
    distance=f/np.clip(f,low,high)-1.
    out=np.abs(distance)>.001
    detail=pd.DataFrame(dict(record=sel[out],symbol=m.fc.columns[m.contracts[sel[out]]],
            date=m.idx[m.dates[sel[out]]],hour=hr[out],mark=f[out],estimate=m.est[sel[out]],
            rate=m.fee[sel[out]],low=low[out],high=high[out],fraction=distance[out]))
    write('settlement_flags.csv',detail)
    print('range',mask.sum(),'fees',len(detail),flush=True)
    tape=hours(m)
    summaries=[];flags=[];missing=[];abnormal=[]
    with scenario(m,tape,'base'):
        for name,period in product(ALL,('whole','late')):
            s,y,j=run(m,plans,name,period,tape=tape,mode='full',gate=False)
            h=audit(m,plans[name],CAP,y,j,tape,'base',gate=False)
            ev=h.ev
            loc=np.searchsorted(sel,ev.src)
            np.testing.assert_array_equal(sel[loc],ev.src)
            bad=out[loc];est=ev.estimated>0
            limit=np.minimum(np.maximum(ev.px,low[loc]),high[loc])
            delta=(ev.px-limit)*ev.units*ev.rate
            g=h.g[ev.cell];t=h.t[ev.cell]
            assert ((m.dates[ev.src]==g)&(m.contracts[ev.src]+m.s==h.j[ev.cell])).all()
            # Did a qualifying short or long target ever depend on a missing opening?
            days=m.idx.get_indexer(y.index)
            ids,w=plans[name]
            sel0=days-2
            day,row=np.nonzero(w[sel0]!=0.)
            col=ids[sel0[day],row]
            valid=m.buf[0,days[day],col]>0.
            for d0,c0 in zip(days[day[~valid]],col[~valid]):
                missing.append(dict(name=name,period=period,signal=m.idx[d0-2].date(),
                      session=m.idx[d0].date(),symbol=m.symbol[c0]))
            for ii in np.flatnonzero(bad):
                flags.append(dict(record=ev.src[ii],name=name,period=period,
                      units=ev.units[ii],amount=ev.amount[ii],reprice=delta[ii]))
            # Daily high/low mismatches flag a need to retain both daily and intraday tests.
            rows=np.searchsorted(b,h.keys).clip(max=len(b)-1)
            unusual=mask[rows]&(b[rows]==h.keys)
            if unusual.any():
                abnormal.append(pd.DataFrame(dict(name=name,period=period,
                            code=h.keys[unusual],before=h.pre[unusual],after=h.post[unusual])))
            summaries.append(dict(name=name,period=period,events=len(ev.src),
                estimated=est.sum(),daily_fallback=(ev.estimated==2).sum(),
                estimated_net=ev.amount[est].sum(),estimated_income=ev.amount[est&(ev.amount>0)].sum(),
                outlier=bad.sum(),flagged_net=ev.amount[bad].sum(),max_bias_usdt=abs(delta[bad]).sum(),
                max_bias_scale=(abs(delta[bad])/h.prev[t[bad]]).sum(),range_cells=unusual.sum(),
                target_orders=len(day),gone_targets=(~valid).sum(),unavailable=s['missing_open'],
                sum_income=ev.amount.sum()))
    write('settlement_impact.csv',summaries)
    write('settlement_positions.csv.gz',flags)
    write('open_absences.csv.gz',missing)
    write('range_positions.csv.gz',pd.concat(abnormal,ignore_index=True) if abnormal else
          pd.DataFrame(columns=['name','period','code','before','after']))
    record('coverage.json',dict(held=int(len(held)),hours=int(len(held)*24),
           trade_cells=int(len(b)),trade_pairs_missing=int(((tape[0,b//m.n,b%m.n]<0)|(tape[2,b//m.n,b%m.n]<0)).sum()),
           daily_vs_hourly=int(mask.sum()),fees=int(use.sum()),outside=int(out.sum()),
           intraday_proxy=int((m.est[sel]==1).sum()),daily_fallback=int((m.est[sel]==2).sum())))


if __name__=='__main__':
    main()
