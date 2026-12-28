"""What reached the account? Admission, fill, carry, close, and squeeze-veto ledger."""
from lab9 import *
from tape9 import hours
from ledger8 import audit,prepare
from accounts9 import product

KEYS=('core_open','core_guard','hot_open','hot_limit','hot_guard','hot_veto','matched_open',
      'matched_guard','positive_guard','negative_guard','replace_open','wide72_open','middle_open',
      'r8_open','restored_open','no_size_open','restored_no_size_open','all_size_open',
      'replace_limit','replace_guard','core_limit','young_open')


def flags(r,d,j):
    p,n=r.pos[d,j],r.neg[d,j]
    return np.select([p&n,p,n],['both','positive','negative'],default='ordinary')


def stages(m,r,plan,pool,core,h,y,raw):
    """Contract-days in the chosen pool. Old sleeve holdings can outlive membership."""
    start=m.idx.get_loc(y.index[0])
    stop=m.idx.get_loc(y.index[-1])
    d,j=np.nonzero(pool[start-2:stop-1])
    d+=start-2
    g=d+2
    keys=g*m.n+j+m.s
    def target(plan):
        ids,w=plan
        key=(np.arange(m.t)[:,None]+2)*m.n+ids
        use=w!=0.
        k=key[use]
        v=w[use]
        assert (np.diff(k)>0.).all() or len(k)==len(np.unique(k))
        order=np.argsort(k)
        loc=order[np.searchsorted(k[order],keys).clip(0,len(order)-1)]
        return np.where(k[loc]==keys,v[loc],0.)
    w=target(plan);v=target(raw)
    loc=np.searchsorted(h.keys,keys).clip(0,len(h.keys)-1)
    active=h.keys[loc]==keys
    before=np.where(active,h.before[loc],0.)
    cut=np.where(active,h.cut[loc],0.)
    post=np.where(active,h.post[loc],0.)
    added=post-cut
    tag=flags(r,d,j)
    new=~core[d,j]
    # Presence in this opportunity set throughout the previous seven close signals.
    seasoned=pd.DataFrame(pool).rolling(7).sum().to_numpy()[d,j]==7
    assert np.all((v>=0.)|seasoned)
    high=r.neg[g-1,j]
    assert np.all((v>=0.)|(w<0.)|high)
    data=pd.DataFrame(dict(signal=m.idx[d],symbol=m.fc.columns[j],
           tier=np.where(new,'increment','core'),group=tag,days=1,seasoned=seasoned,
           raw_long=v>0.,raw_short=v<0.,long=w>0.,short=w<0.,
           vetoed=(v<0.)&(w==0.),pre_short=before<0.,residual_short=(w==0.)&(post<0.),
           add_long=added>0.,add_short=added<0.,start_long=(added>0.)&(cut==0.),
           start_short=(added<0.)&(cut==0.),held_long=post>0.,held_short=post<0.))
    return data


def episodes(m,r,h,y,pool,core):
    """Assign the entire same-sign run to the state on its first fill's signal day.

    Entry and exit in a reversal receive their respective sides' P&L in the
    round 8 ledger. A later top-up stays in the initial episode. 'carry' means
    the lagged sleeve opened after the listing had already left the shortlist.
    """
    ret=h.nav/h.prev-1.
    scale=np.divide(np.log1p(ret),ret,out=np.ones_like(ret),where=ret!=0.)/h.prev*365./len(y)
    frames=[]
    for sign,label in [(1,'long'),(-1,'short')]:
        used=(sign*h.before>0)|(sign*h.post>0)
        cells=np.flatnonzero(used)
        ix=cells[np.lexsort((h.g[cells],h.j[cells]))]
        starts=sign*h.before[ix]<=0
        assert np.all((h.post[ix[starts]]*sign)>0.)
        first=ix[starts]
        ep=starts.cumsum()-1
        assert (h.j[ix]==h.j[first[ep]]).all()
        def agg(v):
            return np.bincount(ep,weights=v[ix],minlength=len(first))
        d=h.g[first]-2
        j=h.j[first]-m.s
        tier=np.select([~pool[d,j],core[d,j]],['carry','core'],default='increment')
        v=getattr(h,label)
        fee=getattr(h,label+'_cost')
        income=getattr(h,label+'_fund')
        total=v+income-fee
        scale1=scale[h.t]
        end=ix[np.r_[np.flatnonzero(starts)[1:]-1,-1]]
        counts=np.bincount(ep)
        assert np.array_equal(h.g[end]-h.g[first]+1,counts)
        assert (sign*h.post[end[h.g[end]<h.g.max()]]<=0).all()
        joined=pd.DataFrame(dict(symbol=m.fc.columns[j],side=label,
             signal=m.idx[d],began=m.idx[d+2],last=m.idx[h.g[end]],tier=tier,
             group=flags(r,d,j),negative_before_fill=r.neg[d+1,j],
             days=counts,still_open=sign*h.post[end]>0.,orders=agg((h.post-h.cut)*sign>0.).astype(int),
             net=agg(total),price=agg(v),fund=agg(income),cost=agg(fee),
             log_net=agg(total*scale1),log_price_after=agg((v-fee)*scale1),log_fund=agg(income*scale1)))
        frames.append(joined)
    out=pd.concat(frames,ignore_index=True)
    compare(out.log_net.sum(),np.log(h.nav[-1]/CAP)*365./len(y),'episode log totals')
    compare(out.net.sum(),h.nav[-1]-CAP,'episode cash totals')
    return out


def carried(m,r,h,y):
    # Residual positions after a negative-fee alert, whether or not a target
    # would have been present in the corresponding unprotected account.
    flag=r.neg[h.g-1,h.j-m.s]
    active=flag&(h.pre<0.)
    residual=flag&(h.post<0.)
    if residual.any():
        assert not (residual&~active).any()
    cash=-(np.minimum(0.,h.asset))/h.prev[h.t]
    pre=m.buf[0,h.g,h.j]*(-h.pre)/h.prev[h.t]
    deficit=np.where(residual,cash,0.)
    encumbered=np.bincount(h.t,weights=deficit,minlength=len(y))
    amt=np.bincount(h.t,weights=np.where(active,pre,0.),minlength=len(y))
    ev=h.ev
    flagged=flag[ev.cell]&(ev.units<0.)
    late=flagged&(ev.hour>=2)
    return dict(pre_alert=int(active.sum()),pre_days=int((amt>0).sum()),pre_max=amt.max(),
        after_alert=int(residual.sum()),after_days=int((encumbered>0).sum()),after_max=encumbered.max(),
        after_single=deficit.max(),after_names=len(np.unique(h.j[residual])),
        after_biggest=m.symbol[h.j[np.argmax(deficit)]] if deficit.max()>0. else '',
        fee_before_cut=ev.amount[flagged&~late].sum(),fee_after_cut=ev.amount[late].sum())


def main():
    m,r,pools,plans=load_locked()
    tape=hours(m)
    prepare(m)
    core=dense_select(m.n-m.s,pools['core'])
    hist=[];opened=[];alerts=[];data=[];forced=[];earn=[];steps=[]
    with scenario(m,tape,'base'):
        for name,period in product(KEYS,('whole','late')):
            k,rule=name.rsplit('_',1)
            raw=plans[k+'_open']
            tag=dict(name=name,period=period)
            pool=dense_select(m.n-m.s,pools[k])
            if k in ('r8','restored','all_size'):
                pool&=r.sizes
            s,y,j=run(m,plans,name,period,CAP,mode='full',tape=tape,gate=False)
            h=audit(m,plans[name],CAP,y,j,tape,'base',gate=False)
            sub=j[j.kind==2].copy()
            if len(sub):
                forced.append(sub.assign(**tag))
            g=stages(m,r,plans[name],pool,core,h,y,raw)
            fields=g.columns[4:]
            hist.append(g.groupby(['tier','group'])[list(fields)].sum().reset_index().assign(**tag))
            if k=='hot' and period=='whole':
                data.append(g[g.tier=='increment'].assign(**tag))
            trial=episodes(m,r,h,y,pool,core)
            if rule in ('guard','veto'):
                assert not trial.loc[trial.side=='short','negative_before_fill'].any()
                alerts.append(dict(**tag,**carried(m,r,h,y)))
            if name in TRACK+('replace_limit','replace_open','replace_guard','core_limit','middle_open','young_open') and period=='whole':
                opened.append(trial.assign(**tag))
            trial['episodes']=1
            keep=['episodes','days','orders','net','price','fund','cost','log_net','log_price_after','log_fund']
            earn.append(trial.groupby(['tier','group','side'])[keep].sum().reset_index().assign(**tag))
            if period=='whole' and name in ('hot_open','hot_guard','middle_open','core_guard','core_open','matched_guard',
                                             'no_size_open','r8_open','restored_open','restored_no_size_open','all_size_open'):
                x=h.nav/h.prev-1.
                scale=np.divide(np.log1p(x),x,out=np.ones_like(x),where=x!=0.)/h.prev*365./len(y)
                f=scale[h.t]
                log=pd.DataFrame(dict(symbol=m.fc.columns[h.j-m.s],net=h.net*f,fund=h.income*f,after=(h.value-h.fee-h.damage)*f))
                sums=log.groupby('symbol').sum().reset_index()
                sums['source']=np.select([sums.symbol.str.endswith('@'),sums.symbol.isin(m.fc.columns[m.extra_start:])],
                                         ['restored','supplement'],default='original')
                steps.append(sums.assign(**tag))
    for label,arr in [('admission_fills.csv',hist),('episodes.csv.gz',opened),('outer_fills.csv.gz',data),
                  ('forced.csv',forced),('origin_summary.csv',earn),('source_attribution.csv.gz',steps)]:
        write(label,pd.concat(arr,ignore_index=True))
    write('veto.csv',alerts)
    print('admission and P&L ledger',len(hist),'accounts',flush=True)


if __name__=='__main__':
    main()
