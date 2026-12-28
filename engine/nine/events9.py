"""Event diagnostics. Never form a target from the future event table.

D close determines flags, rank and side. Hypothetical holds begin immediately
after the D+2 00 settlement and end just after the future 00 settlement.
There are no fills, fees or capacity assumptions in this diagnostic.
"""
from lab9 import *
from inference8 import BLOCKS,means,interval
from itertools import product


def observations(m,r,pools):
    day=indices(m,'whole')-2
    ids=r.ids[day]
    ok=ids>=0
    side=col(r.flow[day],ids)
    side=np.sign(side-np.nanmedian(np.where(ok,side,np.nan),axis=1)[:,None])
    side=np.where(ok,side,0).astype(int)
    rank=col(r.turn[day],ids)
    tier=np.broadcast_to(np.arange(72)>=36,ok.shape)
    hot=col(r.hot[day],ids)
    ordinary=(~hot)&ok&(side!=0)
    # Closest log 30-day turnover, matching on signal date, tier and flow side.
    # Reuse of controls is allowed. Deterministic tie break in liquidity order.
    choice=np.full(ok.shape,-1,dtype='i')
    for upper,long in product((False,True),(-1,1)):
        mask=(tier==upper)&(side==long)&ok
        left,right=np.nonzero(mask&hot)
        match=(ordinary&mask)[left]
        distance=np.abs(np.log(rank[left,right,None])-np.log(rank[left]))
        candidate=np.argmin(np.where(match,distance,np.inf),axis=1)
        choice[left,right]=np.where(match.any(1),candidate,-1)
    t,k=np.nonzero(ok&(side!=0))
    d=day[t];j=ids[t,k];start=d+2
    winner=choice[t,k]
    paired=winner>=0
    location=np.full(ok.shape,-1)
    location[t,k]=np.arange(len(t))
    control=location[t,winner]
    control[~paired]=-1
    assert (control[paired]>=0).all()
    assert not r.hot[d[paired],j[control[paired]]].any()
    assert (side[t,k][paired]==side[t,k][control[paired]]).all()
    sign=side[t,k]
    pos=r.pos[d,j];neg=r.neg[d,j]
    picked=dense_select(m.n-m.s,pools['hot'])[d,j]
    meta=pd.DataFrame(dict(signal=m.idx[d],entry=m.idx[start],symbol=m.fc.columns[j],
           index=d,rank=k+1,tier=np.where(k<36,'core','outer'),side=np.where(sign>0,'long','short'),
           group=np.select([pos&neg,pos,neg],['both','positive','negative'],default='ordinary'),
           first=(pos|neg)&~r.hot[d-1,j],picked=picked,paired=paired,
           peer=np.where(paired,m.fc.columns[j[control]],''),
           rank_gap=np.where(paired,np.abs(k-winner),-1)))
    # Closing one position and replacing capital with cash on any disappearance.
    # Conditional on an entry, include the final available mark, terminal
    # haircut and all cash settlements during the live part of the trade.
    p=m.fo.to_numpy();close=m.mark.to_numpy();hi=m.buf[4,:,m.s:]
    charge0=m.sum_event(np.where(m.hours==0,m.fee*m.settle,0.))
    charge=m.ft.to_numpy()-charge0
    price=p[start,j]
    valid=np.isfinite(price)
    active=valid.copy()
    meta['entered']=valid
    current=np.where(valid,price,1.)
    price=current.copy()
    penalty=np.zeros(len(d));fees=np.zeros(len(d));high=price.copy()
    for h in range(1,8):
        past=np.minimum(start+h-1,m.t-1)
        now=np.minimum(start+h,m.t-1)
        alive=active&np.isfinite(p[now,j])&(start+h<m.t)
        gone=active&~alive&(start+h<m.t)
        mark=np.where(alive,p[now,j],close[past,j])
        high=np.maximum(high,np.where(active,np.maximum(hi[past,j],mark),0.))
        fees+=np.where(active,charge[past,j],0.)+np.where(alive,charge0[now,j],0.)
        penalty+=np.where(gone,.05*mark,0.)
        current=np.where(active,mark,current)
        active=alive
        if h not in (1,3,7):
            continue
        a=meta.copy()
        a['horizon']=h
        a['gone']=penalty>0.
        a['price']=sign*(current/price-1.)-penalty/price
        a['fund']=-sign*fees/price
        a['net']=a.price+a.fund
        a['jump']=high/price-1.
        for pct in (.25,.5,1.):
            a['jump'+str(int(pct*100))]=(a.jump>=pct).astype(float)
        for key in ('price','fund','net','jump','jump25','jump50','jump100'):
            x=a[key].to_numpy()
            a['diff_'+key]=np.where(paired,x-x[control],np.nan)
            assert np.isfinite(x).all()
        yield a.loc[start+h<m.t].reset_index(drop=True)


def summarize(m,frame,rows,comparisons,uncertainty):
    horizon=int(frame.horizon.iloc[0])
    for period in ('whole','late'):
        d=indices(m,period)
        part=frame[frame.entry>=m.idx[d[0]]]
        for (tier,side),group in part.groupby(['tier','side']):
            for label,g in group.groupby('group'):
                rows.append(dict(period=period,tier=tier,side=side,group=label,horizon=horizon,
                       n=len(g),dates=g.signal.nunique(),
                       entries=g.entered.sum(),disappeared=g.gone.sum(),paired=g.paired.sum(),
                       first=g['first'].sum(),selected=g.picked.sum(),unique=g.symbol.nunique(),
                       price=g.price.mean(),price_median=g.price.median(),fund=g.fund.mean(),
                       net=g.net.mean(),win=(g.net>0.).mean(),jump25=g.jump25.mean(),
                       jump50=g.jump50.mean(),jump100=g.jump100.mean(),max_up=g.jump.max()))
            z=group[group.group!='ordinary']
            samples={'all':z,'first':z[z['first']]}
            if tier=='outer':
                samples.update(selected=z[z.picked],first_selected=z[z.picked&z['first']])
            for sample,s in samples.items():
                for label in ('all','positive','negative','both'):
                    chosen=s if label=='all' else s[s.group==label]
                    selection=chosen[chosen.paired]
                    if not len(selection):
                        continue
                    tags=dict(period=period,horizon=horizon,tier=tier,side=side,sample=sample,group=label)
                    detail=dict(**tags,n=len(chosen),pairs=len(selection),dates=selection.signal.nunique(),
                           unique=selection.symbol.nunique(),unique_peers=selection.peer.nunique(),
                           peer_days=len(selection.drop_duplicates(['signal','peer'])),
                           missing_entry=(~chosen.entered).sum(),gone=chosen.gone.sum(),
                           median_rank_gap=selection.rank_gap.median())
                    fields=['price','fund','net','jump','jump25','jump50','jump100']
                    for key in fields:
                        a=selection[key]
                        delta=selection['diff_'+key]
                        detail[key]=a.mean()
                        detail[key+'_control']=(a-delta).mean()
                        detail[key+'_gap']=delta.mean()
                    comparisons.append(detail)
                    if selection.signal.nunique()<30 or tier!='outer' or sample=='first_selected':
                        continue
                    # Equal weight per event-day. Rerun on the same UTC calendar blocks.
                    series=selection.groupby('entry')[['diff_'+k for k in ('price','fund','net','jump50')]].mean()
                    series=series.reindex(m.idx[d[:-horizon]])
                    for k,v in series.items():
                        for block in BLOCKS:
                            estimates=means(v,block)
                            if np.isfinite(estimates).mean()<.91:
                                continue
                            uncertainty.append(dict(**tags,stat=k,block=block,observed=v.mean(),
                                            dates=v.notna().sum(),**interval(estimates)))


def main():
    m,r,pools,plans=load_locked()
    rows=[];pairs=[];bands=[];examples=[]
    for f in observations(m,r,pools):
        summarize(m,f,rows,pairs,bands)
        v=f[(f.tier=='outer')&(f.group!='ordinary')].drop(columns=['index'])
        examples.append(v)
        print('horizon',f.horizon.iloc[0],'all',len(f),'outer flagged',len(v),flush=True)
    write('event_stats.csv',rows)
    write('event_pairs.csv',pairs)
    write('event_intervals.csv.gz',bands)
    write('outer_events.csv.gz',pd.concat(examples,ignore_index=True))


if __name__=='__main__':
    main()
